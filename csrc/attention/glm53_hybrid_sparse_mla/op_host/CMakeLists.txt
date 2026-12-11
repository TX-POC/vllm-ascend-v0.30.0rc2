# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: CANN-2.0
# -----------------------------------------------------------------------------------------------------------
add_op_to_compiled_list()

set(GLM53_HYBRID_SPARSE_MLA_SKIP_HEADER TRUE CACHE INTERNAL "Skip packaging header for this operator")

if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE
        glm53_hybrid_sparse_mla_def.cpp
    )
endif()

add_ops_compile_options(
    OP_NAME Glm53HybridSparseMla
    OPTIONS --cce-auto-sync=off
            -Wno-deprecated-declarations
            -mllvm -cce-vf-remove-membar=false
            -mllvm -cce-aicore-hoist-movemask=false
)

if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE glm53_hybrid_sparse_mla ACLNNTYPE aclnn)
endif()
