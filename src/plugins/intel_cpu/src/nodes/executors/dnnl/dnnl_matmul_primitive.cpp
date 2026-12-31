// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "nodes/executors/dnnl/dnnl_matmul_primitive.hpp"

#include <oneapi/dnnl/dnnl_types.h>

#include <algorithm>
#include <cassert>
#include <common/primitive_attr.hpp>
#include <common/primitive_hashing.hpp>
#include <common/utils.hpp>
#include <cstddef>
#include <iterator>
#include <memory>
#include <oneapi/dnnl/dnnl.hpp>
#include <oneapi/dnnl/dnnl_common.hpp>
#include <utility>
#include <vector>

#include "cpu_memory.h"
#include "cpu_types.h"
#include "dnnl_extension_utils.h"
#include "dnnl_postops_composer.h"
#include "dnnl_utils.hpp"
#include "memory_desc/cpu_memory_desc_utils.h"
#include "memory_desc/dnnl_blocked_memory_desc.h"
#include "memory_desc/dnnl_memory_desc.h"
#include "nodes/executors/dnnl/dnnl_aliases.hpp"
#include "nodes/executors/dnnl/dnnl_shape_agnostic_data.hpp"
#include "nodes/executors/executor.hpp"
#include "nodes/executors/matmul_config.hpp"
#include "nodes/executors/memory_arguments.hpp"
#include "onednn/iml_type_mapper.h"
#include "openvino/core/except.hpp"
#include "openvino/core/type/element_type.hpp"
#include "post_ops.hpp"
#include "thread_pool_imp.hpp"
#include "utils/cpu_utils.hpp"
#include "utils/debug_capabilities.h"
#include "utils/general_utils.h"

#if defined(OPENVINO_ARCH_X86) || defined(OPENVINO_ARCH_X86_64)
#    include <cpu/x64/cpu_isa_traits.hpp>
#endif
#if defined(OPENVINO_ARCH_X86_64)
#    include "utils/precision_support.h"
#endif

namespace ov::intel_cpu {

using namespace dnnl;
using namespace ov::element;
using namespace executor;

// @todo rewrite using hash_builder
size_t DnnlMatMulPrimitive::Key::hash() const {
    using namespace dnnl::impl;
    using namespace dnnl::impl::primitive_hashing;

    size_t seed = 0;

    for (const auto& ptr : {src, wei, bias, dst}) {
        if (ptr) {
            seed = hash_combine(seed, get_md_hash(*ptr->getDnnlDesc().get()));
        }
    }

    seed = hash_combine(seed, get_attr_hash(*attr.get()));
    seed = hash_combine(seed, implType);
    seed = hash_combine(seed, transposeA);
    seed = hash_combine(seed, transposeB);
    seed = hash_combine(seed, fcSemantic);
    seed = hash_combine(seed, sparseWeights);
    seed = hash_combine(seed, sparseWeightsNnz);
    seed = hash_combine(seed, modelType);

    return seed;
}

bool DnnlMatMulPrimitive::Key::operator==(const Key& rhs) const {
    bool result = true;

    if (src != rhs.src) {
        result = result && src && rhs.src && src->getDnnlDesc() == rhs.src->getDnnlDesc();
    }
    if (wei != rhs.wei) {
        result = result && wei && rhs.wei && wei->getDnnlDesc() == rhs.wei->getDnnlDesc();
    }
    if (bias != rhs.bias) {
        result = result && bias && rhs.bias && bias->getDnnlDesc() == rhs.bias->getDnnlDesc();
    }
    if (dst != rhs.dst) {
        result = result && dst && rhs.dst && dst->getDnnlDesc() == rhs.dst->getDnnlDesc();
    }

    result = result && *attr.get() == *rhs.attr.get() && implType == rhs.implType && fcSemantic == rhs.fcSemantic &&
             sparseWeights == rhs.sparseWeights && sparseWeightsNnz == rhs.sparseWeightsNnz &&
             modelType == rhs.modelType && transposeA == rhs.transposeA && transposeB == rhs.transposeB;

    return result;
}

template <typename dimsType>
static dimsType normalizeToRank(const dimsType& vec, size_t rank) {
    if (vec.size() == rank || vec.empty()) {
        return vec;
    }

    dimsType result;
    result.reserve(rank);

    for (size_t i = vec.size(); i < rank; ++i) {
        result.push_back(1);
    }

    result.insert(result.end(), vec.begin(), vec.end());

    return result;
}

template <typename DimsT>
static bool hasShared2DWeights(const DimsT& dims) {
    if (dims.size() < 2) {
        return false;
    }
    return std::all_of(dims.begin(), dims.end() - 2, [](const auto d) {
        return d == 1;
    });
}

static bool shouldFlattenFcTo2D(const bool fcSemantic,
                                const bool useWeightsDecompression,
                                const bool isFp8Weights,
                                const size_t srcRank,
                                const size_t weiRank,
                                const size_t dstRank,
                                const bool staticShared2DWeights) {
    return fcSemantic && (!useWeightsDecompression || !isFp8Weights) && staticShared2DWeights &&
           (srcRank > 2 || weiRank > 2 || dstRank > 2);
}

std::shared_ptr<DnnlMatMulPrimitive> DnnlMatMulPrimitive::create(const MemoryArgs& memory,
                                                                 const MatMulAttrs& attrs,
                                                                 const ExecutorContext::CPtr context,
                                                                 const DnnlShapeAgnosticDataPtr& shapeAgnosticData) {
    auto srcDesc = MemoryDescUtils::convertToDnnlMemoryDesc(memory.at(ARG_SRC)->getDescPtr());
    auto weiDesc = MemoryDescUtils::convertToDnnlMemoryDesc(memory.at(ARG_WEI)->getDescPtr());
    auto biaDesc = MemoryDescUtils::convertToDnnlMemoryDesc(memory.at(ARG_BIAS)->getDescPtr());
    auto dstDesc = MemoryDescUtils::convertToDnnlMemoryDesc(memory.at(ARG_DST)->getDescPtr());

    const auto useWeightsDecompression =
        useWeightsDecompressionImpl(srcDesc->getPrecision(), weiDesc->getPrecision(), attrs.modelType);
    const bool isFp8Weights = any_of(weiDesc->getPrecision(), f8e4m3, f8e5m2);
    const auto srcDnnlDesc = srcDesc->getDnnlDesc();
    const auto weiDnnlDesc = weiDesc->getDnnlDesc();
    const auto dstDnnlDesc = dstDesc->getDnnlDesc();
    if (shouldFlattenFcTo2D(attrs.fcSemantic,
                            useWeightsDecompression,
                            isFp8Weights,
                            srcDnnlDesc.get_ndims(),
                            weiDnnlDesc.get_ndims(),
                            dstDnnlDesc.get_ndims(),
                            hasShared2DWeights(weiDnnlDesc.get_dims()))) {
        if (srcDnnlDesc.get_ndims() > 2) {
            srcDesc =
                DnnlExtensionUtils::makeDescriptor(srcDnnlDesc.reshape(reshapeDownToRank<2>(srcDnnlDesc.get_dims())));
        }
        if (weiDnnlDesc.get_ndims() > 2) {
            weiDesc =
                DnnlExtensionUtils::makeDescriptor(weiDnnlDesc.reshape(reshapeDownToRank<2>(weiDnnlDesc.get_dims())));
        }
        const auto biaDnnlDesc = biaDesc->getDnnlDesc();
        if (!biaDnnlDesc.is_zero() && biaDnnlDesc.get_ndims() != 2) {
            const auto biaDims = biaDnnlDesc.get_ndims() > 2 ? reshapeDownToRank<2>(biaDnnlDesc.get_dims())
                                                             : normalizeToRank(biaDnnlDesc.get_dims(), 2);
            biaDesc = DnnlExtensionUtils::makeDescriptor(biaDnnlDesc.reshape(biaDims));
        }
        if (dstDnnlDesc.get_ndims() > 2) {
            dstDesc =
                DnnlExtensionUtils::makeDescriptor(dstDnnlDesc.reshape(reshapeDownToRank<2>(dstDnnlDesc.get_dims())));
        }
    }

    Key dnnlMatMulKey{srcDesc,
                      weiDesc,
                      biaDesc,
                      dstDesc,
                      shapeAgnosticData->m_primAttrs.attr,
                      shapeAgnosticData->m_implType,
                      attrs.transposeA,
                      attrs.transposeB,
                      attrs.fcSemantic,
                      attrs.sparseWeights,
                      attrs.sparseWeightsNnz,
                      attrs.modelType};

    const auto defaultImplType = shapeAgnosticData->m_implType;

    auto builder = [&context, defaultImplType](const Key& dnnlKey) {
        return std::make_shared<DnnlMatMulPrimitive>(dnnlKey,
                                                     context->getEngine(),
                                                     context->getThreadPool(),
                                                     context->getImplPriorities(),
                                                     defaultImplType);
    };

    auto runtimeCache = context->getRuntimeCache();
    const auto result = runtimeCache->getOrCreate(dnnlMatMulKey, builder);
    const auto& primitive = result.first;
    assert(primitive);

    return primitive;
}

DnnlMemoryDescPtr DnnlMatMulPrimitive::makeTransposedWeightDescriptor(const DnnlMemoryDescPtr& srcDesc,
                                                                      const DnnlMemoryDescPtr& dstDesc,
                                                                      const MatMulAttrs& attrs) {
    OPENVINO_ASSERT(attrs.constantWeights, "DnnlMatmulExecutor: constant weights are expected");

    auto getDims = [](const dnnl::memory::desc& desc, const bool transpose) {
        auto dims = desc.get_dims();
        if (transpose) {
            std::swap(dims[dims.size() - 1], dims[dims.size() - 2]);
        }

        return dims;
    };

    auto getFormat = [](const size_t rank, const bool transpose) {
        switch (rank) {
        case 2:
            return transpose ? dnnl::memory::format_tag::ab : dnnl::memory::format_tag::ba;
        case 3:
            return transpose ? dnnl::memory::format_tag::abc : dnnl::memory::format_tag::acb;
        default:
            OPENVINO_THROW("DnnlMatmulExecutor: unsupported weights rank: ", rank);
        }
    };

    const auto& rawWeiDesc = srcDesc->getDnnlDesc();
    const auto rawWeiDims = rawWeiDesc.get_dims();
    const auto weiDesc = (attrs.fcSemantic && rawWeiDesc.get_ndims() > 2 && hasShared2DWeights(rawWeiDims) &&
                          dstDesc->getDnnlDesc().get_ndims() == 2)
                             ? rawWeiDesc.reshape(reshapeDownToRank<2>(rawWeiDims))
                             : rawWeiDesc;
    const auto wDataType = weiDesc.get_data_type();
    /* in case the second input is constant we can transpose weights beforehand
     * and avoid transposition during execution */
    const auto wDims = getDims(weiDesc, attrs.transposeB);
    /**
     * We need to transpose weights in two scenarios:
     * - dnnl matmul is used as FullyConnected executor and weights are not transposed yet (optimization to pack weights
     *   in one step)
     * - dnnl mamtul is used as MatMul executor with transposeB equal to true. This case is just theoretical since
     *   currently we always convert MatMul operation with constant second input to FullyConnected operation.
     */
    const bool transpose = attrs.fcSemantic ? attrs.weightsNonTransposed : attrs.transposeB;
    const auto format = getFormat(weiDesc.get_ndims(), transpose);
    const auto transposedWeiDesc = dnnl::memory::desc{wDims, wDataType, format};

    const auto reshapedWeiDesc = transposedWeiDesc.reshape(dstDesc->getDnnlDesc().get_dims());

    return DnnlExtensionUtils::makeDescriptor(reshapedWeiDesc);
}

static DnnlPrimitiveAttrs createPrimitiveAttrs(const MatMulAttrs& attrs,
                                               const MemoryArgs& memory,
                                               const ExecutorContext::CPtr& context,
                                               bool useWeightsDecompression,
                                               bool weightsNonTransposed) {
    const auto& srcDesc = memory.at(ARG_SRC)->getDescPtr();
    const auto& weiDesc = memory.at(ARG_WEI)->getDescPtr();
    const auto& dstDesc = memory.at(ARG_DST)->getDescPtr();
    const auto& biasDesc = memory.at(ARG_BIAS)->getDescPtr();

    const bool staticShared2DWeights =
        !weiDesc->getShape().isDynamic() && hasShared2DWeights(weiDesc->getShape().getStaticDims());
    const auto& originalDims = dstDesc->getShape().getMinDims();
    const bool isF32HalfFloat = srcDesc->getPrecision() == f32 && any_of(weiDesc->getPrecision(), f16, bf16);
    const bool isFp8Weights = any_of(weiDesc->getPrecision(), f8e4m3, f8e5m2);
    const bool flattenTo2D = shouldFlattenFcTo2D(attrs.fcSemantic,
                                                 useWeightsDecompression,
                                                 isFp8Weights,
                                                 srcDesc->getShape().getRank(),
                                                 weiDesc->getShape().getRank(),
                                                 originalDims.size(),
                                                 staticShared2DWeights);
    auto dims = (flattenTo2D && originalDims.size() > 2) ? reshapeDownToRank<2>(originalDims) : originalDims;
    if (attrs.fcSemantic && staticShared2DWeights && !dims.empty()) {
        const auto& weiDims = weiDesc->getShape().getStaticDims();
        dims.back() = weiDims[weiDims.size() - 2];
    }

    auto isINT8 =
        any_of(srcDesc->getPrecision(), ov::element::u8, ov::element::i8) && weiDesc->getPrecision() == ov::element::i8;
    auto outputDataType = DnnlExtensionUtils::ElementTypeToDataType(dstDesc->getPrecision());
    const size_t weiRankForScale =
        attrs.fcSemantic ? (flattenTo2D ? 2
                                        : std::max({srcDesc->getShape().getRank(),
                                                    weiDesc->getShape().getRank(),
                                                    biasDesc->empty() ? size_t{0} : biasDesc->getShape().getRank(),
                                                    dstDesc->getShape().getRank()}))
                         : dims.size();
    const int weiScaleMaskPerChannel = 1 << (weiRankForScale - 1);

    DnnlPostOpsComposer dnnlpoc(attrs.postOps,
                                context->getEngine(),
                                dims,
                                dims.size() - 1,
                                isINT8,
                                weiScaleMaskPerChannel,
                                memory,
                                outputDataType,
                                attrs.dqScales);

    if (memory.count(ARG_WEI | ARG_ATTR_SCALES) != 0U) {
        const auto& weiStaticDims = weiDesc->getShape().getStaticDims();
        const auto maxRank =
            std::max({srcDesc->getShape().getRank(), weiDesc->getShape().getRank(), dstDesc->getShape().getRank()});
        const auto normWeiDims =
            flattenTo2D ? reshapeDownToRank<2>(weiStaticDims) : normalizeToRank(weiStaticDims, maxRank);
        if (auto it = memory.find(ARG_WEI | ARG_ATTR_SCALES); it != memory.end()) {
            auto dstPrc = ov::element::f32;
            dnnlpoc.appendDecompressionScales(it->second, !weightsNonTransposed, dstPrc, normWeiDims);
        }
        if (auto it = memory.find(ARG_WEI | ARG_ATTR_ZERO_POINTS); it != memory.end()) {
            const auto& zp = it->second;
            const auto zpPrc = zp->getPrecision();
            // Upconvert 4-bit ZPs to 8-bit: oneDNN rejects u4/s4 descriptors with odd inner strides.
            ov::element::Type dstPrc = i32;
            if (zpPrc == u4) {
                dstPrc = u8;
            } else if (zpPrc == i4) {
                dstPrc = i8;
            } else if (any_of(zpPrc, i32, i8, u8)) {
                dstPrc = zpPrc;
            }
            dnnlpoc.appendDecompressionZeroPoints(zp, !weightsNonTransposed, dstPrc, normWeiDims);
        }
    }

    auto primAttrs = dnnlpoc.compose();
    if (useWeightsDecompression && !isF32HalfFloat) {
        primAttrs.attr.set_fpmath_mode(fpmath_mode::any, true);
    }
    // by default fp16 matmul ACL kernels accumulate into fp32
    // the default behaviour is changed by using f16 accumulator to improve performance
#if defined(OPENVINO_ARCH_ARM) || defined(OPENVINO_ARCH_ARM64)
    if (srcDesc->getPrecision() == ov::element::f16 && weiDesc->getPrecision() == ov::element::f16 &&
        dstDesc->getPrecision() == ov::element::f16) {
        primAttrs.attr.set_accumulation_mode(dnnl::accumulation_mode::f16);
    }
#endif

    return primAttrs;
}

static dnnl::matmul::primitive_desc createDescriptorInternalAsFc(const dnnl::memory::desc& inputDesc,
                                                                 const dnnl::memory::desc& weightDesc,
                                                                 const dnnl::memory::desc& biasDesc,
                                                                 const dnnl::memory::desc& outputDesc,
                                                                 const dnnl::primitive_attr& attr,
                                                                 const dnnl::engine& engine,
                                                                 const bool useSparseWeights,
                                                                 const size_t sparseWeightsNnz,
                                                                 const bool useWeightsDecompression,
                                                                 const bool allowEmpty) {
    auto weiDims = weightDesc.get_dims();
    std::swap(weiDims[weiDims.size() - 1], weiDims[weiDims.size() - 2]);

    const bool isFp8Weights =
        any_of(weightDesc.get_data_type(), memory::data_type::f8_e4m3, memory::data_type::f8_e5m2);
    const bool flattenTo2D = shouldFlattenFcTo2D(true,
                                                 useWeightsDecompression,
                                                 isFp8Weights,
                                                 inputDesc.get_ndims(),
                                                 weightDesc.get_ndims(),
                                                 outputDesc.get_ndims(),
                                                 hasShared2DWeights(weiDims));
    const auto maxRank =
        flattenTo2D
            ? 2
            : std::max({inputDesc.get_ndims(), weightDesc.get_ndims(), biasDesc.get_ndims(), outputDesc.get_ndims()});
    const auto inpDims =
        flattenTo2D ? reshapeDownToRank<2>(inputDesc.get_dims()) : normalizeToRank(inputDesc.get_dims(), maxRank);
    const auto biaDims = flattenTo2D && biasDesc.get_ndims() > 2 ? reshapeDownToRank<2>(biasDesc.get_dims())
                                                                 : normalizeToRank(biasDesc.get_dims(), maxRank);
    const auto outDims =
        flattenTo2D ? reshapeDownToRank<2>(outputDesc.get_dims()) : normalizeToRank(outputDesc.get_dims(), maxRank);
    weiDims = flattenTo2D ? reshapeDownToRank<2>(weiDims) : normalizeToRank(weiDims, maxRank);

    const dnnl::memory::desc inputsDesc = inputDesc.reshape(inpDims);
    const dnnl::memory::desc outputsDesc = outputDesc.reshape(outDims);
    auto newBiasDesc = !biasDesc.is_zero() ? biasDesc.reshape(biaDims) : biasDesc;

    auto idt = inputDesc.get_data_type();
    auto wdt = idt;
    if (useWeightsDecompression) {
        wdt = weightDesc.get_data_type();
    } else if (any_of(idt, dnnl::memory::data_type::u8, dnnl::memory::data_type::s8)) {
        wdt = memory::data_type::s8;
    }

    const dnnl::memory::desc weightsDesc =
        useSparseWeights ? dnnl::memory::desc::packed(weiDims, wdt, static_cast<dnnl::memory::dim>(sparseWeightsNnz))
                         : dnnl::memory::desc(weiDims, wdt, memory::format_tag::any);

    return {engine, inputsDesc, weightsDesc, newBiasDesc, outputsDesc, attr, allowEmpty};
}

static dnnl::matmul::primitive_desc createDescriptorInternal(const dnnl::memory::desc& inputDesc,
                                                             const dnnl::memory::desc& weightDesc,
                                                             const dnnl::memory::desc& biasDesc,
                                                             const dnnl::memory::desc& outputDesc,
                                                             const dnnl::primitive_attr& attr,
                                                             const dnnl::engine& engine,
                                                             const bool transposeA,
                                                             const bool transposeB,
                                                             const bool allowEmpty) {
    auto transposeDesc = [](const dnnl::memory::desc& md) {
        auto dims = md.get_dims();
        if (dims.size() < 2) {
            return md;
        }

        auto strides = md.get_strides();
        std::swap(dims[dims.size() - 1], dims[dims.size() - 2]);
        std::swap(strides[strides.size() - 1], strides[strides.size() - 2]);

        return dnnl::memory::desc(dims, md.get_data_type(), strides);
    };

    const dnnl::memory::desc& inputDescToUse = transposeA ? transposeDesc(inputDesc) : inputDesc;
    const dnnl::memory::desc& weightDescToUse = transposeB ? transposeDesc(weightDesc) : weightDesc;

    const size_t biasRank = biasDesc.get_ndims();
    const size_t outputRank = outputDesc.get_ndims();
    const dnnl::memory::desc& biasDescToUse = biasRank == outputRank
                                                  ? biasDesc
                                                  : dnnl::memory::desc(normalizeToRank(biasDesc.get_dims(), outputRank),
                                                                       biasDesc.get_data_type(),
                                                                       memory::format_tag::any);

    return {engine, inputDescToUse, weightDescToUse, biasDescToUse, outputDesc, attr, allowEmpty};
}

static dnnl::matmul::primitive_desc createDescriptor(const dnnl::memory::desc& inputDesc,
                                                     const dnnl::memory::desc& weightDesc,
                                                     const dnnl::memory::desc& biasDesc,
                                                     const dnnl::memory::desc& outputDesc,
                                                     const dnnl::primitive_attr& attr,
                                                     const dnnl::engine& engine,
                                                     const bool transposeA,
                                                     const bool transposeB,
                                                     const bool useSparseWeights,
                                                     const size_t sparseWeightsNnz,
                                                     const bool useWeightsDecompression,
                                                     const bool fcSemantic,
                                                     const bool allowEmpty) {
    if (fcSemantic) {
        return createDescriptorInternalAsFc(inputDesc,
                                            weightDesc,
                                            biasDesc,
                                            outputDesc,
                                            attr,
                                            engine,
                                            useSparseWeights,
                                            sparseWeightsNnz,
                                            useWeightsDecompression,
                                            allowEmpty);
    }
    return createDescriptorInternal(inputDesc,
                                    weightDesc,
                                    biasDesc,
                                    outputDesc,
                                    attr,
                                    engine,
                                    transposeA,
                                    transposeB,
                                    allowEmpty);
}

static dnnl::matmul::primitive_desc createDescriptorWithFallback(const dnnl::memory::desc& inputDesc,
                                                                 const dnnl::memory::desc& weightDesc,
                                                                 const dnnl::memory::desc& biasDesc,
                                                                 const dnnl::memory::desc& outputDesc,
                                                                 const dnnl::primitive_attr& attr,
                                                                 const dnnl::engine& engine,
                                                                 const bool transposeA,
                                                                 const bool transposeB,
                                                                 const bool useSparseWeights,
                                                                 const size_t sparseWeightsNnz,
                                                                 const bool useWeightsDecompression,
                                                                 const bool fcSemantic) {
#if defined(OPENVINO_ARCH_ARM) || defined(OPENVINO_ARCH_ARM64)
    if (attr.get_accumulation_mode() == dnnl::accumulation_mode::f16) {
        if (auto desc = createDescriptor(inputDesc,
                                         weightDesc,
                                         biasDesc,
                                         outputDesc,
                                         attr,
                                         engine,
                                         transposeA,
                                         transposeB,
                                         useSparseWeights,
                                         sparseWeightsNnz,
                                         useWeightsDecompression,
                                         fcSemantic,
                                         true)) {
            return desc;
        }
        auto fallbackAttr = dnnl::primitive_attr(DnnlExtensionUtils::clone_primitive_attr(attr.get()));
        fallbackAttr.set_accumulation_mode(dnnl::accumulation_mode::strict);
        return createDescriptor(inputDesc,
                                weightDesc,
                                biasDesc,
                                outputDesc,
                                fallbackAttr,
                                engine,
                                transposeA,
                                transposeB,
                                useSparseWeights,
                                sparseWeightsNnz,
                                useWeightsDecompression,
                                fcSemantic,
                                false);
    }
#endif
    if (useSparseWeights) {
        if (auto desc = createDescriptor(inputDesc,
                                         weightDesc,
                                         biasDesc,
                                         outputDesc,
                                         attr,
                                         engine,
                                         transposeA,
                                         transposeB,
                                         true,
                                         sparseWeightsNnz,
                                         useWeightsDecompression,
                                         fcSemantic,
                                         true)) {
            return desc;
        }
        return createDescriptor(inputDesc,
                                weightDesc,
                                biasDesc,
                                outputDesc,
                                attr,
                                engine,
                                transposeA,
                                transposeB,
                                false,
                                0,
                                useWeightsDecompression,
                                fcSemantic,
                                false);
    }
    return createDescriptor(inputDesc,
                            weightDesc,
                            biasDesc,
                            outputDesc,
                            attr,
                            engine,
                            transposeA,
                            transposeB,
                            useSparseWeights,
                            sparseWeightsNnz,
                            useWeightsDecompression,
                            fcSemantic,
                            false);
}

static primitive_desc createPrimitiveDesc(const dnnl::memory::desc& inputDesc,
                                          const dnnl::memory::desc& weightDesc,
                                          const dnnl::memory::desc& biasDesc,
                                          const dnnl::memory::desc& outputDesc,
                                          const dnnl::primitive_attr& attr,
                                          const dnnl::engine& engine,
                                          const std::vector<impl_desc_type>& implPriorities,
                                          const impl_desc_type defaultImplType,
                                          const bool transposeA,
                                          const bool transposeB,
                                          const bool useSparseWeights,
                                          const size_t sparseWeightsNnz,
                                          const bool useWeightsDecompression,
                                          const bool fcSemantic) {
    auto prim_desc = createDescriptorWithFallback(inputDesc,
                                                  weightDesc,
                                                  biasDesc,
                                                  outputDesc,
                                                  attr,
                                                  engine,
                                                  transposeA,
                                                  transposeB,
                                                  useSparseWeights,
                                                  sparseWeightsNnz,
                                                  useWeightsDecompression,
                                                  fcSemantic);

    if (defaultImplType == impl_desc_type::undef) {
        struct PrimitiveDescWithPriority {
            dnnl::primitive_desc prim_desc;
            size_t priority = 0UL;
        };

        PrimitiveDescWithPriority prim_desc_w_priority{dnnl::primitive_desc(), implPriorities.size()};
        const bool first_match = implPriorities.front() == impl_desc_type::unknown;

        DnnlExtensionUtils::for_each_implementation(
            prim_desc,
            first_match,
            [&](impl_desc_type implType) {  // is acceptable implementation
                return contains(implPriorities, implType);
            },
            [&](dnnl::primitive_desc& desc) {  // is implementation with highest priority
                const impl_desc_type descImplType = parse_impl_name(desc.impl_info_str());
                const auto it = std::find(implPriorities.begin(), implPriorities.end(), descImplType);
                const size_t priorityId = std::distance(implPriorities.begin(), it);
                const size_t highestPriority = prim_desc_w_priority.priority;
                if (priorityId < highestPriority) {
                    auto desc_copy = dnnl::primitive_desc(DnnlExtensionUtils::clone_primitive_desc(desc.get(true)));
                    prim_desc_w_priority = {std::move(desc_copy), priorityId};
                }
            });

        return prim_desc_w_priority.prim_desc;
    }

    OPENVINO_ASSERT(prim_desc, "Failed to create matmul primitive descriptor");
    auto first_desc = dnnl::matmul::primitive_desc(prim_desc.get());

    const auto searchImplType =
        defaultImplType == ov::intel_cpu::brgemm_sparse_avx512_amx ? ov::intel_cpu::brgemm_avx512_amx : defaultImplType;
    const bool found = DnnlExtensionUtils::find_implementation(prim_desc, searchImplType);

    if (found) {
        return std::move(prim_desc);
    }

    return std::move(first_desc);
}

static std::pair<VectorDims, VectorDims> makeDummyInputDims(const Shape& in0,
                                                            const Shape& in1,
                                                            const Shape& out,
                                                            bool transposeA,
                                                            bool transposeB) {
    OPENVINO_ASSERT(in0.getRank() >= 2 && in1.getRank() >= 2, "Can't create dummy inputs with rank less 2");
    OPENVINO_ASSERT((in0.getRank() == in1.getRank()) && (in1.getRank() == out.getRank()),
                    "Can't create dummy inputs if argument shapes ranks are not equal");

    auto swapTranspDims = [&](VectorDims& in0, VectorDims& in1) {
        if (transposeA) {
            std::swap(in0[in0.size() - 1], in0[in0.size() - 2]);
        }
        if (transposeB) {
            std::swap(in1[in1.size() - 1], in1[in1.size() - 2]);
        }
    };

    auto inDims0 = in0.getDims();
    auto inDims1 = in1.getDims();
    auto outDims = out.getDims();

    auto minDims0 = in0.getMinDims();
    auto maxDims0 = in0.getMaxDims();
    auto minDims1 = in1.getMinDims();
    auto maxDims1 = in1.getMaxDims();

    swapTranspDims(inDims0, inDims1);
    swapTranspDims(minDims0, minDims1);
    swapTranspDims(maxDims0, maxDims1);

    auto fillDummy = [&](size_t idx0, size_t idx1) {
        if (inDims0[idx0] == Shape::UNDEFINED_DIM && inDims1[idx1] == Shape::UNDEFINED_DIM) {
            inDims0[idx0] = inDims1[idx1] = std::min(std::min(maxDims0[idx0], maxDims1[idx1]),
                                                     std::max(std::max(minDims0[idx0], minDims1[idx1]),
                                                              static_cast<Dim>(MemoryDescUtils::DEFAULT_DUMMY_VAL)));
        } else {
            if (inDims0[idx0] == Shape::UNDEFINED_DIM && inDims1[idx1] != Shape::UNDEFINED_DIM) {
                if (inDims1[idx1] == 1 && minDims0[idx0] != Shape::UNDEFINED_DIM) {
                    inDims0[idx0] = std::max<Dim>(minDims0[idx0], 1);
                } else {
                    inDims0[idx0] = inDims1[idx1];
                }
            } else if (inDims0[idx0] != Shape::UNDEFINED_DIM && inDims1[idx1] == Shape::UNDEFINED_DIM) {
                if (inDims0[idx0] == 1 && minDims1[idx1] != Shape::UNDEFINED_DIM) {
                    inDims1[idx1] = std::max<Dim>(minDims1[idx1], 1);
                } else {
                    inDims1[idx1] = inDims0[idx0];
                }
            }
        }
    };

    // fill k
    fillDummy(inDims0.size() - 1, inDims1.size() - 2);

    // fill m, n
    if (outDims[outDims.size() - 2] != Shape::UNDEFINED_DIM) {
        inDims0[inDims0.size() - 2] = outDims[outDims.size() - 2];
    } else if (inDims0[inDims0.size() - 2] == Shape::UNDEFINED_DIM) {
        inDims0[inDims0.size() - 2] =
            std::min(maxDims0[inDims0.size() - 2],
                     std::max(minDims0[inDims0.size() - 2], static_cast<Dim>(MemoryDescUtils::DEFAULT_DUMMY_VAL)));
    }

    if (outDims[outDims.size() - 1] != Shape::UNDEFINED_DIM) {
        inDims1[inDims1.size() - 1] = outDims[outDims.size() - 1];
    } else if (inDims1[inDims1.size() - 1] == Shape::UNDEFINED_DIM) {
        inDims1[inDims1.size() - 1] =
            std::min(maxDims1[inDims1.size() - 1],
                     std::max(minDims1[inDims1.size() - 1], static_cast<Dim>(MemoryDescUtils::DEFAULT_DUMMY_VAL)));
    }

    // fill batches
    for (size_t i = 0; i < inDims0.size() - 2; i++) {
        if (outDims[i] != Shape::UNDEFINED_DIM) {
            inDims0[i] = outDims[i];
            inDims1[i] = outDims[i];
        } else {
            fillDummy(i, i);
        }
    }

    swapTranspDims(inDims0, inDims1);

    return {inDims0, inDims1};
}

static VectorDims makeDummyOutputDims(const VectorDims& inShape0,
                                      const VectorDims& inShape1,
                                      bool transposeA,
                                      bool transposeB,
                                      const size_t outRank) {
    VectorDims outputShape(outRank, 1);
    const size_t inRank0 = inShape0.size();
    const size_t inRank1 = inShape1.size();
    // fill m, n
    outputShape[outRank - 2] = transposeA ? inShape0[inRank0 - 1] : inShape0[inRank0 - 2];
    outputShape[outRank - 1] = transposeB ? inShape1[inRank1 - 2] : inShape1[inRank1 - 1];

    for (size_t i = 0; i < outRank - 2; i++) {
        outputShape[i] = std::max(inShape0[i], inShape1[i]);
    }

    return outputShape;
}

bool DnnlMatMulPrimitive::isSupportedIntWeightsDecompressionType(const ov::element::Type weightsType) {
    return any_of(weightsType, u8, i8, u4, i4);
}

bool DnnlMatMulPrimitive::useWeightsDecompressionImpl(const ov::element::Type inputType,
                                                      const ov::element::Type weightsType,
                                                      const ov::intel_cpu::Config::ModelType modelType) {
#if defined(OPENVINO_ARCH_X86_64)
    if (!dnnl::impl::cpu::x64::mayiuse(dnnl::impl::cpu::x64::avx2)) {
        return false;
    }
    // bf16/f16 x fp8: copy-B upconverts the weights to xf16, then a plain xf16 GEMM runs.
    if (any_of(weightsType, f8e4m3, f8e5m2)) {
        return hasFp8WeightsDecompressionSupport(inputType);
    }
    if (modelType == ov::intel_cpu::Config::ModelType::LLM && inputType == f32 && any_of(weightsType, f16, bf16)) {
        return true;
    }
    if (isSupportedIntWeightsDecompressionType(weightsType)) {
        if (inputType == f32) {
            return true;
        }
        if (inputType == bf16) {
            return dnnl::impl::cpu::x64::mayiuse(dnnl::impl::cpu::x64::avx512_core_bf16);
        }
        if (inputType == f16) {
            return dnnl::impl::cpu::x64::mayiuse(dnnl::impl::cpu::x64::avx512_core_fp16);
        }
    }
    return false;
#else
    return any_of(inputType, f32, bf16, f16) && isSupportedIntWeightsDecompressionType(weightsType);
#endif
}

bool DnnlMatMulPrimitive::isSupportedDecompressionGroupSize(const size_t groupSize, const size_t ic) {
    // oneDNN matmul requires grouped decompression scales/zero-points (1 < group_size < K) to be a multiple of 16.
    return groupSize > 0 && ic % groupSize == 0 && (groupSize == 1 || groupSize == ic || groupSize % 16 == 0);
}

static impl_desc_type implTypeFromPrimDesc(const dnnl::primitive_desc& primDesc) {
    const auto implType = parse_impl_name(primDesc.impl_info_str());
    if (implType == ov::intel_cpu::brgemm_avx512_amx &&
        primDesc.weights_desc().get_format_kind() == memory::format_kind::sparse) {
        return ov::intel_cpu::brgemm_sparse_avx512_amx;
    }

    return implType;
}

DnnlShapeAgnosticDataPtr DnnlMatMulPrimitive::createShapeAgnosticData(const MatMulAttrs& attrs,
                                                                      const MemoryArgs& memory,
                                                                      const ExecutorContext::CPtr& context,
                                                                      const bool cacheWeights) {
    DEBUG_LOG("Creating shape agnostic data");
    auto srcDesc = memory.at(ARG_SRC)->getDescPtr();
    auto weiDesc = memory.at(ARG_WEI)->getDescPtr();
    auto dstDesc = memory.at(ARG_DST)->getDescPtr();
    const auto& biasDesc = memory.at(ARG_BIAS)->getDescPtr();

    const auto useWeightsDecompression =
        useWeightsDecompressionImpl(srcDesc->getPrecision(), weiDesc->getPrecision(), attrs.modelType);
    const auto postOpData =
        createPrimitiveAttrs(attrs, memory, context, useWeightsDecompression, attrs.weightsNonTransposed);

    if (srcDesc->getShape().isDynamic() || weiDesc->getShape().isDynamic() || dstDesc->getShape().isDynamic()) {
        if (attrs.fcSemantic && !weiDesc->getShape().isDynamic() &&
            hasShared2DWeights(weiDesc->getShape().getStaticDims()) &&
            dstDesc->getShape().getRank() >= srcDesc->getShape().getRank()) {
            // FC semantic: static shared 2D weights ([1..., OC, IC]) with arbitrary-rank dynamic src/dst,
            // so only src/dst get dummy dims; K == IC and N == OC are taken from the static weights.
            const auto& weiDims = weiDesc->getShape().getStaticDims();
            auto srcDummyDims = MemoryDescUtils::makeDummyShape(srcDesc->getShape()).getStaticDims();
            srcDummyDims.back() = weiDims[weiDims.size() - 1];
            VectorDims dstDummyDims(dstDesc->getShape().getRank(), 1);
            const size_t batchRank = srcDummyDims.size() - 1;
            const size_t startIdx = dstDummyDims.size() - batchRank - 1;
            for (size_t i = 0; i < batchRank; i++) {
                dstDummyDims[i + startIdx] = srcDummyDims[i];
            }
            dstDummyDims.back() = weiDims[weiDims.size() - 2];

            srcDesc = std::make_shared<DnnlBlockedMemoryDesc>(srcDesc->getPrecision(), Shape(srcDummyDims));
            dstDesc = std::make_shared<DnnlBlockedMemoryDesc>(dstDesc->getPrecision(), Shape(dstDummyDims));
        } else {
            const auto& srcShape = srcDesc->getShape();
            const auto& weiShape = weiDesc->getShape();
            auto [inDymmyDims, weiDymmyDims] =
                makeDummyInputDims(srcShape, weiShape, dstDesc->getShape(), attrs.transposeA, attrs.transposeB);
            const auto& outDymmyDims = makeDummyOutputDims(inDymmyDims,
                                                           weiDymmyDims,
                                                           attrs.transposeA,
                                                           attrs.transposeB,
                                                           dstDesc->getShape().getRank());
            srcDesc = std::make_shared<DnnlBlockedMemoryDesc>(srcDesc->getPrecision(), Shape(inDymmyDims));
            weiDesc = std::make_shared<DnnlBlockedMemoryDesc>(weiDesc->getPrecision(), Shape(weiDymmyDims));
            dstDesc = std::make_shared<DnnlBlockedMemoryDesc>(dstDesc->getPrecision(), Shape(outDymmyDims));
        }
    }

    const dnnl::memory::desc srcDnnlDesc = MemoryDescUtils::convertToDnnlMemoryDesc(srcDesc)->getDnnlDesc();
    const dnnl::memory::desc weiDnnlDesc = MemoryDescUtils::convertToDnnlMemoryDesc(weiDesc)->getDnnlDesc();
    const dnnl::memory::desc dstDnnlDesc = MemoryDescUtils::convertToDnnlMemoryDesc(dstDesc)->getDnnlDesc();
    const dnnl::memory::desc biaDnnlDesc = MemoryDescUtils::convertToDnnlMemoryDesc(biasDesc)->getDnnlDesc();

    const auto primDesc = createPrimitiveDesc(srcDnnlDesc,
                                              weiDnnlDesc,
                                              biaDnnlDesc,
                                              dstDnnlDesc,
                                              postOpData.attr,
                                              context->getEngine(),
                                              context->getImplPriorities(),
                                              impl_desc_type::undef,
                                              attrs.transposeA,
                                              attrs.transposeB,
                                              attrs.sparseWeights,
                                              attrs.sparseWeightsNnz,
                                              useWeightsDecompression,
                                              attrs.fcSemantic);

    if (attrs.constantWeights && cacheWeights) {
        const auto weightsDesc = DnnlExtensionUtils::makeDescriptor(primDesc.weights_desc());
        auto originalWeightsDesc = MemoryDescUtils::convertToDnnlMemoryDesc(weiDesc);

        if (attrs.fcSemantic) {
            originalWeightsDesc = makeTransposedWeightDescriptor(originalWeightsDesc, weightsDesc, attrs);
        }

        // ignore the result since we just need to put the packed weights into the cache
        (void)utils::prepareWeightsMemory(originalWeightsDesc, weightsDesc, memory.at(ARG_WEI), context);
    }

    const auto defaultImpType = implTypeFromPrimDesc(primDesc);

    return std::make_shared<DnnlShapeAgnosticData>(postOpData, defaultImpType);
}

DnnlMatMulPrimitive::DnnlMatMulPrimitive(const Key& key,
                                         const dnnl::engine& engine,
                                         const std::shared_ptr<ThreadPool>& threadPool,
                                         const std::vector<impl_desc_type>& implPriorities,
                                         const impl_desc_type defaultImplType)
    : m_stream(make_stream(engine, threadPool)),
      m_primDesc(createPrimitiveDesc(
          key.src->getDnnlDesc(),
          key.wei->getDnnlDesc(),
          key.bias->getDnnlDesc(),
          key.dst->getDnnlDesc(),
          key.attr,
          engine,
          implPriorities,
          defaultImplType,
          key.transposeA,
          key.transposeB,
          key.sparseWeights,
          key.sparseWeightsNnz,
          useWeightsDecompressionImpl(key.src->getPrecision(), key.wei->getPrecision(), key.modelType),
          key.fcSemantic)),
      m_implType(implTypeFromPrimDesc(m_primDesc)),
      m_srcDesc(DnnlExtensionUtils::makeDescriptor(m_primDesc.src_desc())),
      m_weiDesc(DnnlExtensionUtils::makeDescriptor(m_primDesc.weights_desc())),
      m_dstDesc(DnnlExtensionUtils::makeDescriptor(m_primDesc.dst_desc())),
      m_scratchPadDesc(DnnlExtensionUtils::makeDescriptor(m_primDesc.scratchpad_desc())),
      m_prim(primitive(m_primDesc)) {}

void DnnlMatMulPrimitive::execute(const dnnl_primitive_args& primArgs) const {
    m_prim.execute(m_stream, primArgs);
}

}  // namespace ov::intel_cpu
