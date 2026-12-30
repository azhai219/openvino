// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "common_test_utils/node_builders/constant.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"
#include "utils/fusing_test_utils.hpp"
#include "transformations/rt_info/decompression.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/assign.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/read_value.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/transpose.hpp"
#include "utils/general_utils.h"

using namespace CPUTestUtils;

namespace ov {
namespace test {

/* This test checks MatMul weights constant folding on CPU plugin side and cover two optimizations:
    1. Decompressing Convert FP16 -> FP32 CF (FuseFCAndConvertOnWeights in cpu graph optimizer)
    2. Transpose CF (FuseFCAndTransposeOnWeights in cpu graph optimizer)

 * 1. Graph with decompressing Convert FP16 -> FP32. The Convert node should be removed on the CPU plugin side.
 * Graph before:
   ------------             ------------
   |Input(f32)|             |Input(f16)|
   ------------             ------------
        |                        |
        |         ---------------------------------
        |         |Convert(decompression f16->f32)|
        |         ---------------------------------
        |                        |
    -----------------------------------------------
    |                   MatMul                    |
    -----------------------------------------------
                          |
                       --------
                       |Output|
                       --------

 * Exec graph:
   ------------    ------------
   |Input(f32)|    |Input(f16)|
   ------------    ------------
        |               |
   ----------------------------
   |      FullyConnected      |
   ----------------------------
                 |
              --------
              |Output|
              --------

 * 2. Graph with Transpose. In case of (transpose_b == false), ConvertMatMulToFC() transformation should insert Transpose on weights.
 * It must not fold and must remain in the execution graph.
 * Graph before:
   ------------             ------------
   |Input(f32)|             |Input(f32)|
   ------------             ------------
        |                        |
   -------------------------------------
   |   MatMul(transpose_b == false)    |
   -------------------------------------
                    |
                 --------
                 |Output|
                 --------

 * Exec graph:
   ------------    ------------
   |Input(f32)|    |Input(f32)|
   ------------    ------------
        |               |
        |         -------------
        |         | Transpose |
        |         -------------
        |               |
   ----------------------------
   |      FullyConnected      |
   ----------------------------
                 |
              --------
              |Output|
              --------
*/

using MatMulDecompressConvertParams = std::tuple<std::vector<InputShape>,  // input shapes
                                                 std::pair<bool, bool>,    // transposeA, transposeB
                                                 ElementType,              // weights precision
                                                 ov::AnyMap,               // additional config
                                                 CPUSpecificParams>;

class MatMulDecompressConvertTest : public testing::WithParamInterface<MatMulDecompressConvertParams>,
                                    virtual public SubgraphBaseTest,
                                    public CPUTestsBase {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<MatMulDecompressConvertParams>& obj) {
        const auto& [inputShapes, transpose, weiElemType, additionalConfig, cpuParams] = obj.param;
        std::ostringstream result;
        for (const auto& shape : inputShapes) {
            result << ov::test::utils::partialShape2str({shape.first}) << "_";
        }
        result << "TS=";
        for (const auto& shape : inputShapes) {
            result << "(";
            if (!shape.second.empty()) {
                auto itr = shape.second.begin();
                do {
                    result << ov::test::utils::vec2str(*itr);
                } while (++itr != shape.second.end() && result << "_");
            }
            result << ")_";
        }
        result << "transpose_a=" << transpose.first << "_";
        result << "transpose_b=" << transpose.second << "_";

        result << "weiLemType=" << weiElemType << "_";

        result << "config=(";
        for (const auto& configEntry : additionalConfig) {
            result << configEntry.first << ", " << configEntry.second.as<std::string>() << ":";
        }
        result << ")";

        result << CPUTestsBase::getTestCaseName(cpuParams);

        return result.str();
    }

protected:
    template <typename T>
    void transpose_shape(T& shape) {
        OPENVINO_ASSERT(shape.size() > 1);
        std::swap(*(shape.end() - 1), *(shape.end() - 2));
    }

    void check_fc_weights_precision(ElementType expectedWeiElemType) const {
        auto getExecValue = [](const ov::Node::RTMap& rtInfo, const std::string& paramName) -> std::string {
            auto it = rtInfo.find(paramName);
            OPENVINO_ASSERT(rtInfo.end() != it);
            return it->second.as<std::string>();
        };

        const auto execFunction = compiledModel.get_runtime_model();
        ASSERT_NE(nullptr, execFunction);
        for (const auto& fcNode : execFunction->get_ops()) {
            if (getExecValue(fcNode->get_rt_info(), ov::exec_model_info::LAYER_TYPE) == "FullyConnected") {
                const auto& constNode = fcNode->get_input_node_shared_ptr(1);
                ov::element::Type expectedType(
                    getExecValue(constNode->get_rt_info(), ov::exec_model_info::OUTPUT_PRECISIONS));
                ASSERT_EQ(expectedType, expectedWeiElemType);
            }
        }
    }

    void SetUp() override {
        targetDevice = ov::test::utils::DEVICE_CPU;
        const auto& [inputShapes, transpose, origWeiConstElemType, additionalConfig, cpuParams] = this->GetParam();
        std::tie(inFmts, outFmts, priority, selectedType) = cpuParams;

        init_input_shapes(inputShapes);

        bool transpA = transpose.first;
        bool transpB = transpose.second;

        if (transpA)
            transposeCount++;
        if (!transpB)
            transposeCount++;

        if (transpA) {
            transpose_shape(inputDynamicShapes[0]);
            for (auto& shapes : targetStaticShapes) {
                transpose_shape(shapes[0]);
            }
        }
        if (transpB) {
            transpose_shape(inputDynamicShapes[1]);
            for (auto& shapes : targetStaticShapes) {
                transpose_shape(shapes[1]);
            }
        }

        const auto& inShapeA = inputDynamicShapes[0];
        const auto& inShapeB = inputDynamicShapes[1];

        configuration.insert(additionalConfig.begin(), additionalConfig.end());

        ElementType netType = ElementType::f32;
        ElementType convertOutType = ElementType::f32;
        auto weiConstElemType = origWeiConstElemType;
        if (intel_cpu::contains_key_value(additionalConfig, {ov::hint::inference_precision.name(), ov::element::bf16})) {
            convertOutType = inType = outType = netType = ElementType::bf16;
            weiConstElemType = (weiConstElemType != ElementType::f32) ? weiConstElemType : ElementType::bf16;
        } else {
            inType = outType = netType;
        }

        std::string cpuNodeType = "FullyConnected";
        selectedType = makeSelectedTypeStr(selectedType, outType);

        ov::ParameterVector params{std::make_shared<ov::op::v0::Parameter>(inType, inShapeA)};
        std::shared_ptr<ov::Node> inputB = ov::test::utils::make_constant(weiConstElemType, inShapeB.get_shape());
        if (weiConstElemType == ElementType::f16 || weiConstElemType == ElementType::bf16) {
            inputB = std::make_shared<ov::op::v0::Convert>(inputB, convertOutType);
            mark_as_decompression(inputB);
        }
        expectedWeiConstElemType = weiConstElemType;

        auto matMul = std::make_shared<ov::op::v0::MatMul>(params[0], inputB, transpA, transpB);

        function = CPUTestsBase::create_ov_model(netType, params, matMul, cpuNodeType);
    }

    virtual void check_execution_graph() {
        CheckPluginRelatedResults(compiledModel, "FullyConnected");
        CheckNumberOfNodesWithType(compiledModel, "FullyConnected", fullyConnectedCount);
        CheckNumberOfNodesWithType(compiledModel, "Transpose", transposeCount);
        CheckNumberOfNodesWithType(compiledModel, "Convert", convertCount);
        CheckNumberOfNodesWithType(compiledModel, "Reorder", 0);
        check_fc_weights_precision(expectedWeiConstElemType);
    }

    size_t fullyConnectedCount = 1;
    size_t transposeCount = 0;
    size_t convertCount = 0;
    ElementType expectedWeiConstElemType = ElementType::f32;
};

TEST_P(MatMulDecompressConvertTest, CompareWithRefs) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    run();
    check_execution_graph();
}

namespace {

const std::vector<std::pair<bool, bool>> transposeParams = {
    {false, false},
    {false, true},
    {true, false},
    {true, true},
};

const std::vector<std::vector<InputShape>> inputShapes2D = {
    static_shapes_to_test_representation({{2, 3}, {3, 4}}),
    {{{-1, -1}, {{2, 3}, {5, 3}}}, {{3, 4}, {{3, 4}, {3, 4}}}},
};

const std::vector<std::vector<InputShape>> inputShapes3D = {
    static_shapes_to_test_representation({{2, 2, 3}, {3, 4}}),
    static_shapes_to_test_representation({{2, 3}, {1, 3, 4}}),
    static_shapes_to_test_representation({{1, 2, 3}, {1, 3, 4}}),
    {{{-1, -1, -1}, {{2, 2, 3}, {3, 5, 3}}}, {{3, 4}, {{3, 4}, {3, 4}}}},
    {{{-1, -1}, {{2, 3}, {5, 3}}}, {{1, 3, 4}, {{1, 3, 4}, {1, 3, 4}}}},
    {{{-1, -1, -1}, {{1, 2, 3}, {1, 5, 3}}}, {{1, 3, 4}, {{1, 3, 4}, {1, 3, 4}}}},
};

ov::AnyMap emptyConfig = {/* empty config */};

std::vector<ov::AnyMap> filter_additional_config_bf16() {
    std::vector<ov::AnyMap> additionalConfig;
    if (ov::with_cpu_x86_avx512_core()) {
        additionalConfig.push_back({{ov::hint::inference_precision(ov::element::bf16)}});
    }
    return additionalConfig;
}

std::vector<CPUSpecificParams> filter_specific_params(bool trySetMlas) {
    std::vector<CPUSpecificParams> specificParams;
#if defined(OPENVINO_ARCH_ARM) || defined(OPENVINO_ARCH_ARM64)
    specificParams.push_back(CPUSpecificParams{{}, {}, {"acl"}, "acl"});
#else
    if (trySetMlas) {
#ifdef OV_CPU_WITH_MLAS
        specificParams.push_back(CPUSpecificParams{{}, {}, {"gemm_mlas"}, "gemm_mlas"});
#endif
    }
    // try set onednn jit params if we can't or shouldn't use mlas
    if (specificParams.empty()) {
        if (ov::with_cpu_x86_avx512_core()) {
            specificParams.push_back(CPUSpecificParams{{}, {}, {"brgemm_avx512"}, "brgemm_avx512"});
        } else if (ov::with_cpu_x86_avx2()) {
            specificParams.push_back(CPUSpecificParams{{}, {}, {"brgemm_avx2"}, "brgemm_avx2"});
        }
    }
#endif
    return specificParams;
}

std::vector<CPUSpecificParams> filter_specific_params_bf16() {
    std::vector<CPUSpecificParams> specificParams;
    specificParams.push_back(CPUSpecificParams{{}, {}, {"jit_gemm"}, "jit_gemm"});
    return specificParams;
}

const auto testParams2D_FP32_smoke = ::testing::Combine(::testing::ValuesIn(inputShapes2D),
                                                        ::testing::ValuesIn(transposeParams),
                                                        ::testing::Values(ElementType::f32),
                                                        ::testing::Values(emptyConfig),
                                                        ::testing::ValuesIn(filter_specific_params(true)));

INSTANTIATE_TEST_SUITE_P(smoke_FC_2D_FP32,
                         MatMulDecompressConvertTest,
                         testParams2D_FP32_smoke,
                         MatMulDecompressConvertTest::getTestCaseName);

const auto testParams2D_smoke = ::testing::Combine(::testing::ValuesIn(inputShapes2D),
                                                   ::testing::ValuesIn(transposeParams),
                                                   ::testing::Values(ElementType::f16, ElementType::bf16),
                                                   ::testing::Values(emptyConfig),
                                                   ::testing::ValuesIn(filter_specific_params(false)));

INSTANTIATE_TEST_SUITE_P(smoke_FC_2D,
                         MatMulDecompressConvertTest,
                         testParams2D_smoke,
                         MatMulDecompressConvertTest::getTestCaseName);

const auto testParams2D_BF16_smoke = ::testing::Combine(::testing::ValuesIn(inputShapes2D),
                                                        ::testing::ValuesIn(transposeParams),
                                                        ::testing::Values(ElementType::f32, ElementType::f16),
                                                        ::testing::ValuesIn(filter_additional_config_bf16()),
                                                        ::testing::ValuesIn(filter_specific_params_bf16()));

INSTANTIATE_TEST_SUITE_P(smoke_FC_2D_BF16,
                         MatMulDecompressConvertTest,
                         testParams2D_BF16_smoke,
                         MatMulDecompressConvertTest::getTestCaseName);

const auto testParams3D_FP32_smoke = ::testing::Combine(::testing::ValuesIn(inputShapes3D),
                                                        ::testing::ValuesIn(transposeParams),
                                                        ::testing::Values(ElementType::f32),
                                                        ::testing::Values(emptyConfig),
                                                        ::testing::ValuesIn(filter_specific_params(true)));

INSTANTIATE_TEST_SUITE_P(smoke_FC_3D_FP32,
                         MatMulDecompressConvertTest,
                         testParams3D_FP32_smoke,
                         MatMulDecompressConvertTest::getTestCaseName);

const auto testParams3D_smoke = ::testing::Combine(::testing::ValuesIn(inputShapes3D),
                                                        ::testing::ValuesIn(transposeParams),
                                                        ::testing::Values(ElementType::f16, ElementType::bf16),
                                                        ::testing::Values(emptyConfig),
                                                        ::testing::ValuesIn(filter_specific_params(false)));

INSTANTIATE_TEST_SUITE_P(smoke_FC_3D,
                         MatMulDecompressConvertTest,
                         testParams3D_smoke,
                         MatMulDecompressConvertTest::getTestCaseName);

const auto testParams3D_BF16_smoke = ::testing::Combine(::testing::ValuesIn(inputShapes3D),
                                                        ::testing::ValuesIn(transposeParams),
                                                        ::testing::Values(ElementType::f32, ElementType::f16),
                                                        ::testing::ValuesIn(filter_additional_config_bf16()),
                                                        ::testing::ValuesIn(filter_specific_params_bf16()));

INSTANTIATE_TEST_SUITE_P(smoke_FC_3D_BF16,
                         MatMulDecompressConvertTest,
                         testParams3D_BF16_smoke,
                         MatMulDecompressConvertTest::getTestCaseName);

}  // namespace

/* This test covers decompression convert with several consumers.
 * Graph before:
   ------------              ------------            ------------
   |Input(f32)|              |Input(f16)|            |Input(f32)|
   ------------              ------------            ------------
        |                         |                         |
        |         ---------------------------------         |
        |         |Convert(decompression f16->f32)|         |
        |         ---------------------------------         |
        |             |                       |             |
    -----------------------               -----------------------
    |       MatMul        |               |       MatMul        |
    -----------------------               -----------------------
                      |                       |
                   ---------------------------------
                   |             Concat            |
                   ---------------------------------
                                   |
                                --------
                                |Output|
                                --------

 * Exec graph:
   ------------   --------------------------------   ------------
   |Input(f32)|   |           Input(f16)         |   |Input(f32)|
   ------------   --------------------------------   ------------
        |             |                       |             |
    -----------------------               -----------------------
    |       MatMul        |               |       MatMul        |
    -----------------------               -----------------------
                      |                       |
                   ---------------------------------
                   |             Concat            |
                   ---------------------------------
                                   |
                                --------
                                |Output|
                                --------
*/

class MatMulDecompressConvertTest2 : public MatMulDecompressConvertTest {
protected:
    void SetUp() override {
        targetDevice = ov::test::utils::DEVICE_CPU;
        const auto& [inputShapes, transpose, origWeiConstElemType, additionalConfig, cpuParams] = this->GetParam();
        std::tie(inFmts, outFmts, priority, selectedType) = cpuParams;

        init_input_shapes(inputShapes);

        bool transpA = transpose.first;
        bool transpB = transpose.second;

        fullyConnectedCount = 2;
        if (transpA)
            transposeCount += 2;
        if (!transpB)
            transposeCount += 2;

        if (transpA) {
            transpose_shape(inputDynamicShapes[0]);
            for (auto& shapes : targetStaticShapes) {
                transpose_shape(shapes[0]);
            }
            transpose_shape(inputDynamicShapes[1]);
            for (auto& shapes : targetStaticShapes) {
                transpose_shape(shapes[1]);
            }
        }
        if (transpB) {
            transpose_shape(inputDynamicShapes[2]);
            for (auto& shapes : targetStaticShapes) {
                transpose_shape(shapes[2]);
            }
        }

        const auto& inShapeFC0 = inputDynamicShapes[0];
        const auto& inShapeFC1 = inputDynamicShapes[1];
        const auto& inShapeWeights = inputDynamicShapes[2];

        configuration.insert(additionalConfig.begin(), additionalConfig.end());

        ElementType netType = ElementType::f32;
        ElementType convertOutType = ElementType::f32;
        auto weiConstElemType = origWeiConstElemType;
        if (intel_cpu::contains_key_value(additionalConfig, {ov::hint::inference_precision.name(), ov::element::bf16})) {
            convertOutType = inType = outType = netType = ElementType::bf16;
            weiConstElemType = (weiConstElemType != ElementType::f32) ? weiConstElemType : ElementType::bf16;
        } else {
            inType = outType = netType;
        }

        std::string cpuNodeType = "FullyConnected";
        selectedType = makeSelectedTypeStr(selectedType, outType);

        ov::ParameterVector params;
        for (auto&& shape : {inShapeFC0, inShapeFC1}) {
            params.push_back(std::make_shared<ov::op::v0::Parameter>(inType, shape));
        }
        std::shared_ptr<ov::Node> inputWeights = ov::test::utils::make_constant(weiConstElemType, inShapeWeights.get_shape());
        if (weiConstElemType == ElementType::f16) {
            inputWeights = std::make_shared<ov::op::v0::Convert>(inputWeights, convertOutType);
            mark_as_decompression(inputWeights);
        }
        expectedWeiConstElemType = weiConstElemType;

        auto matMul0 = std::make_shared<ov::op::v0::MatMul>(params[0], inputWeights, transpA, transpB);
        auto matMul1 = std::make_shared<ov::op::v0::MatMul>(params[1], inputWeights, transpA, transpB);

        auto concat = std::make_shared<ov::op::v0::Concat>(ov::NodeVector{matMul0, matMul1}, 0);

        function = CPUTestsBase::create_ov_model(netType, params, concat, cpuNodeType);
    }
};

TEST_P(MatMulDecompressConvertTest2, CompareWithRefs) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    run();
    check_execution_graph();
}

namespace {

const auto testParams2D_FP16_2_smoke =
    ::testing::Combine(::testing::Values(static_shapes_to_test_representation({{2, 3}, {2, 3}, {3, 4}})),
                       ::testing::Values(std::pair<bool, bool>{false, true}, std::pair<bool, bool>{true, false}),
                       ::testing::Values(ElementType::f16),
                       ::testing::Values(emptyConfig),
                       ::testing::ValuesIn(filter_specific_params(false)));

INSTANTIATE_TEST_SUITE_P(smoke_FC_2D_FP16_2,
                         MatMulDecompressConvertTest2,
                         testParams2D_FP16_2_smoke,
                         MatMulDecompressConvertTest2::getTestCaseName);

}  // namespace


/* This test covers NNCF-case when decompression convert has not only MatMul consumer.
 * Graph before:
   ------------             ---------------
   |Input(f32)|             |Constant(f16)|
   ------------             ---------------
        |                         |
        |         ---------------------------------
        |         |Convert(decompression f16->f32)|
        |         ---------------------------------
        |             |                       | 
    ----------------------------        -----------------------
    |MatMul (transposed_b=true)|        |       Result        |
    ----------------------------        -----------------------
              |
    -----------------------
    |       Result        |
    -----------------------

 * Exec graph:
   ------------     -----------------------------
   |Input(f32)|     |       Constant(f16)       |
   ------------     -----------------------------
        |             |                   |
        |        -------------      ---------------------
        |        | Transpose |      | Convert(f16->f32) |
        |        -------------      ---------------------
        |             |                       |
    -----------------------        -----------------------
    |    FullyConnected   |        |       Result        |
    -----------------------        -----------------------
              |
    -----------------------
    |       Result        |
    -----------------------
*/

class MatMulDecompressConvertTest3 : public MatMulDecompressConvertTest {
protected:
    void SetUp() override {
        targetDevice = ov::test::utils::DEVICE_CPU;
        const auto& [inputShapes, transpose, weiConstElemType, additionalConfig, cpuParams] = this->GetParam();
        std::tie(inFmts, outFmts, priority, selectedType) = cpuParams;

        init_input_shapes(inputShapes);

        bool transpA = transpose.first;
        bool transpB = transpose.second;

        if (transpA)
            transposeCount++;
        if (!transpB)
            transposeCount++;

        if (transpA) {
            transpose_shape(inputDynamicShapes[0]);
            for (auto& shapes : targetStaticShapes) {
                transpose_shape(shapes[0]);
            }
        }
        if (transpB) {
            transpose_shape(inputDynamicShapes[1]);
            for (auto& shapes : targetStaticShapes) {
                transpose_shape(shapes[1]);
            }
        }

        const auto& inShapeA = inputDynamicShapes[0];
        const auto& inShapeB = inputDynamicShapes[1];

        configuration.insert(additionalConfig.begin(), additionalConfig.end());

        ElementType netType = ElementType::f32;
        ElementType convertOutType = ElementType::f32;
        inType = outType = netType;

        std::string cpuNodeType = "FullyConnected";
        selectedType = makeSelectedTypeStr(selectedType, outType);

        ov::ParameterVector params{std::make_shared<ov::op::v0::Parameter>(inType, inShapeA)};
        std::shared_ptr<ov::Node> inputB = ov::test::utils::make_constant(weiConstElemType, inShapeB.get_shape());
        inputB = std::make_shared<ov::op::v0::Convert>(inputB, convertOutType);
        mark_as_decompression(inputB);
        expectedWeiConstElemType = weiConstElemType;
        convertCount = 1;

        auto matMul = std::make_shared<ov::op::v0::MatMul>(params[0], inputB, transpA, transpB);
        auto result0 = std::make_shared<ov::op::v0::Result>(matMul);
        auto result1 = std::make_shared<ov::op::v0::Result>(inputB);
        result1->set_friendly_name("ConstantResult");

        modifyGraph(netType, params, matMul);
        function = std::make_shared<ov::Model>(ov::ResultVector{result0, result1}, params, "MatMulDecompressed3");
    }

    void check_execution_graph() override {
        MatMulDecompressConvertTest::check_execution_graph();

        // Check that Result has correct shape: the same as origin Constant
        const auto results = compiledModel.outputs();
        const auto result_it = std::find_if(results.cbegin(), results.cend(),
                                      [](const ov::Output<const ov::Node>& out) {
                                        return out.get_node()->get_friendly_name() == "ConstantResult";
                                        });
        ASSERT_NE(result_it, results.cend())
            << "Target Result has not been found!";
        ASSERT_EQ(result_it->get_partial_shape(), inputDynamicShapes[1])
            << "Target Result has not origin shape. It has: " << result_it->get_partial_shape() << " but should have origin: " << inputDynamicShapes[1];
    }
};

TEST_P(MatMulDecompressConvertTest3, CompareWithRefs) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    run();
    check_execution_graph();
}

namespace {
const auto testParams2D_FP16_3_smoke =
    ::testing::Combine(::testing::Values(static_shapes_to_test_representation({{1, 16, 32}, {32, 64}})),
                       ::testing::Values(std::pair<bool, bool>{false, false}),
                       ::testing::Values(ElementType::f16),
                       ::testing::Values(emptyConfig),
                       ::testing::ValuesIn(filter_specific_params(false)));

INSTANTIATE_TEST_SUITE_P(smoke_FC_2D_FP16_3,
                         MatMulDecompressConvertTest3,
                         testParams2D_FP16_3_smoke,
                         MatMulDecompressConvertTest3::getTestCaseName);

}  // namespace

using MatMulDecompressConvertLLMParams = std::tuple<std::vector<InputShape>,  // input shapes
                                                    ElementType,              // weights precision (f16 / bf16)
                                                    bool,                     // with bias
                                                    CPUSpecificParams>;

class MatMulDecompressConvertLLMTest : public testing::WithParamInterface<MatMulDecompressConvertLLMParams>,
                                       virtual public SubgraphBaseTest,
                                       public CPUTestsBase {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<MatMulDecompressConvertLLMParams>& obj) {
        const auto& [inputShapes, weiConstElemType, withBias, cpuParams] = obj.param;
        std::ostringstream result;
        result << "IS=(";
        for (const auto& shape : inputShapes) {
            result << ov::test::utils::partialShape2str({shape.first}) << "_";
        }
        result << ")_TS=";
        for (const auto& shape : inputShapes) {
            result << "(";
            if (!shape.second.empty()) {
                for (const auto& itr : shape.second) {
                    result << ov::test::utils::vec2str(itr);
                }
            }
            result << ")";
        }
        result << "_weiPrc=" << weiConstElemType;
        result << "_bias=" << (withBias ? "true" : "false");
        result << CPUTestsBase::getTestCaseName(cpuParams);
        return result.str();
    }

protected:
    void SetUp() override {
        targetDevice = ov::test::utils::DEVICE_CPU;
        const auto& [inputShapes, weiConstElemType, withBias, cpuParams] = this->GetParam();
        std::tie(inFmts, outFmts, priority, selectedType) = cpuParams;

        init_input_shapes(inputShapes);

        inType = outType = ElementType::f32;
        expectedWeiConstElemType = weiConstElemType;
        selectedType = makeSelectedTypeStr(selectedType, outType);

        auto param = std::make_shared<ov::op::v0::Parameter>(inType, inputDynamicShapes[0]);
        const size_t ic = static_cast<size_t>(inputDynamicShapes[0][2].get_length());
        const size_t oc = ic;
        const size_t numHeads = 2;
        const size_t headDim = oc / numHeads;

        std::shared_ptr<ov::Node> weights = ov::test::utils::make_constant(weiConstElemType, ov::Shape{oc, ic});
        weights = std::make_shared<ov::op::v0::Convert>(weights, ElementType::f32);
        mark_as_decompression(weights);

        std::shared_ptr<ov::Node> fcOut = std::make_shared<ov::op::v0::MatMul>(param, weights, false, true);
        if (withBias) {
            auto bias = ov::test::utils::make_constant(ElementType::f32, ov::Shape{1, 1, oc});
            fcOut = std::make_shared<ov::op::v1::Add>(fcOut, bias);
        }

        auto reshapePattern = ov::op::v0::Constant::create(ElementType::i64,
                                                           ov::Shape{4},
                                                           std::vector<int64_t>{0, 0, static_cast<int64_t>(numHeads),
                                                                                static_cast<int64_t>(headDim)});
        auto reshaped = std::make_shared<ov::op::v1::Reshape>(fcOut, reshapePattern, true);
        auto perm = ov::op::v0::Constant::create(ElementType::i64, ov::Shape{4}, std::vector<int64_t>{0, 2, 1, 3});
        auto qkv = std::make_shared<ov::op::v1::Transpose>(reshaped, perm);

        auto kvShape = ov::PartialShape{1, static_cast<int64_t>(numHeads), -1, static_cast<int64_t>(headDim)};
        auto initVal = ov::op::v0::Constant::create(ElementType::f32, ov::Shape{1, numHeads, 0, headDim}, {});
        auto kVarInfo = ov::op::util::VariableInfo{kvShape, ElementType::f32, "k_cache"};
        auto vVarInfo = ov::op::util::VariableInfo{kvShape, ElementType::f32, "v_cache"};
        auto kVar = std::make_shared<ov::op::util::Variable>(kVarInfo);
        auto vVar = std::make_shared<ov::op::util::Variable>(vVarInfo);

        auto kPast = std::make_shared<ov::op::v6::ReadValue>(initVal, kVar);
        auto vPast = std::make_shared<ov::op::v6::ReadValue>(initVal, vVar);
        auto kConcat = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{kPast, qkv}, 2);
        auto vConcat = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{vPast, qkv}, 2);
        auto kAssign = std::make_shared<ov::op::v6::Assign>(kConcat, kVar);
        auto vAssign = std::make_shared<ov::op::v6::Assign>(vConcat, vVar);

        auto sdpa = std::make_shared<ov::op::v13::ScaledDotProductAttention>(qkv, kConcat, vConcat, false);
        auto result = std::make_shared<ov::op::v0::Result>(sdpa);

        function = std::make_shared<ov::Model>(ov::ResultVector{result},
                                               ov::SinkVector{kAssign, vAssign},
                                               ov::ParameterVector{param},
                                               "MatMulDecompressConvertLLM");
    }

    void infer() override {
        SubgraphBaseTest::infer();
        inferRequest.reset_state();
    }

    void check_execution_graph() {
        CheckPluginRelatedResults(compiledModel, "FullyConnected");
        CheckNumberOfNodesWithType(compiledModel, "FullyConnected", 1);
        CheckNumberOfNodesWithType(compiledModel, "Convert", 0);
        const auto execGraph = compiledModel.get_runtime_model();
        for (const auto& op : execGraph->get_ops()) {
            const auto& rtInfo = op->get_rt_info();
            const auto layerTypeIt = rtInfo.find(ov::exec_model_info::LAYER_TYPE);
            if (layerTypeIt != rtInfo.end() && layerTypeIt->second.as<std::string>() == "FullyConnected") {
                const auto weiType = op->get_input_element_type(1);
                ASSERT_EQ(weiType, expectedWeiConstElemType);
            }
        }
    }

    ElementType expectedWeiConstElemType = ElementType::f32;
};

TEST_P(MatMulDecompressConvertLLMTest, CompareWithRefs) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    run();
    check_execution_graph();
}

namespace {
const std::vector<std::vector<InputShape>> inputShapesLLM = {
    {{{-1, -1, 32}, {{1, 4, 32}, {1, 7, 32}}}},
};

const auto testParamsLLM_smoke = ::testing::Combine(::testing::ValuesIn(inputShapesLLM),
                                                    ::testing::Values(ElementType::f16, ElementType::bf16),
                                                    ::testing::Values(false, true),
                                                    ::testing::ValuesIn(filter_specific_params(false)));

INSTANTIATE_TEST_SUITE_P(smoke_FC_LLM_HalfFloat,
                         MatMulDecompressConvertLLMTest,
                         testParamsLLM_smoke,
                         MatMulDecompressConvertLLMTest::getTestCaseName);
}  // namespace

}  // namespace test
}  // namespace ov
