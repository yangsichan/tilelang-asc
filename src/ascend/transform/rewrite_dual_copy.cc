/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */

/*!
 * \file rewrite_dual_copy.cc
 * \brief Validate A6 single-AIV copy routing before scheduling.
 */

#include <tvm/arith/analyzer.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include "ascend/op/copy.h"
#include "support/check.h"

namespace tvm {
namespace tl {

using namespace tirx;

namespace {

// Keep the pass entry point for callers constructing their own pipeline.
// Validate both software splits and hardware Fixpipe routes here, before
// projection could discard a copy targeting an absent subcore.
class A6CopyValidator : public StmtExprVisitor {
  void VisitStmt_(const AttrStmtNode *op) final {
    const auto *iv = op->node.as<IterVarNode>();
    if (op->attr_key == tirx::attr::thread_extent && iv &&
        iv->thread_tag == "cthread") {
      TVM_FFI_CHECK(is_one(op->value), ValueError)
          << "A6 requires a single AIV (cthread extent 1)";
      analyzer_.Bind(iv->var, make_zero(iv->var.dtype()));
    }
    StmtExprVisitor::VisitStmt_(op);
  }

  void VisitExpr_(const CallNode *op) final {
    if (IsAscendCopyCall(op) && !op->annotations.empty()) {
      AscendCopy copy(op->args, op->annotations);
      TVM_FFI_CHECK(copy->dual_dst_ctl == 0 && !op->annotations.count("double"),
                    ValueError)
          << "A6 has one AIV and does not support T.dual_copy. Use T.copy "
             "with a full tile or explicit single-AIV slices.";
      TVM_FFI_CHECK(analyzer_.CanProveEqual(copy->sub_blockid, Integer(0)),
                    ValueError)
          << "A6 requires sub_blockid=0, got " << copy->sub_blockid;
    }
    StmtExprVisitor::VisitExpr_(op);
  }

  arith::Analyzer analyzer_;
};

} // namespace

tvm::transform::Pass RewriteDualCopy() {
  auto pass_func = [](PrimFunc func, const IRModule &,
                      const tvm::transform::PassContext &) {
    A6CopyValidator validator;
    validator(func->body);
    return func;
  };
  return tirx::transform::CreatePrimFuncPass(pass_func, 0, "tl.RewriteDualCopy",
                                             {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.transform.RewriteDualCopy", RewriteDualCopy);
}

} // namespace tl
} // namespace tvm
