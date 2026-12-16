// SPDX-License-Identifier: Apache-2.0
// Copyright (c) The pliron-common-dialects contributors

//! Tests for verifying the correctness of [CFToLLVM] rewrite patterns
//! that convert control flow operations to their LLVM IR counterparts.

#![cfg(feature = "llvm")]

use pliron::{
    builtin::{
        op_interfaces::{RegionBranchOpInterface, RegionSuccessor, SingleBlockRegionVerifyErr},
        ops::ModuleOp,
    },
    combine::Parser,
    context::{Context, Ptr},
    graph::walkers::{self, IRNode},
    init_env_logger_for_tests, input_error_noloc,
    irbuild::dialect_conversion::apply_dialect_conversion,
    irfmt::parsers::spaced,
    location,
    op::{Op, op_cast, verify_op},
    operation::Operation,
    parsable::{self, state_stream_from_iterator},
    printable::Printable,
    result::ExpectOk,
};
use pliron_llvm::llvm_sys::{core::LLVMContext, lljit::SimpleJIT};

use expect_test::expect;
use pliron_common_dialects::cf::{
    op_interfaces::YieldingRegionsVerifyErr, ops::IfOpVerifyErr, to_llvm::CFToLLVM,
};

/// Describe the region edges of every region branch op in `root`, one edge per line,
/// and then the successor regions of each of its regions.
fn region_edges_summary(ctx: &Context, root: Ptr<Operation>) -> String {
    let mut ops = Vec::new();
    walkers::uninterruptible::immutable::walk_op(
        ctx,
        &mut ops,
        &walkers::WALKCONFIG_PREORDER_FORWARD,
        root,
        |_, ops, node| {
            if let IRNode::Operation(op) = node {
                ops.push(op);
            }
        },
    );
    let mut summary = String::new();
    for op in ops {
        let op_dyn = Operation::get_op_dyn(op, ctx);
        let Some(iface) = op_cast::<dyn RegionBranchOpInterface>(op_dyn.as_ref()) else {
            continue;
        };
        for edge in iface.region_edges(ctx) {
            summary += &format!("{}: {}\n", op_dyn.get_opid(), edge.disp(ctx));
        }
        for region in op.deref(ctx).regions() {
            let successors = iface
                .successor_regions(ctx, region)
                .into_iter()
                .map(|successor| RegionSuccessor::Region(successor).disp(ctx).to_string())
                .collect::<Vec<_>>()
                .join(", ");
            summary += &format!(
                "{}: {} successors: [{successors}], repetitive: {}\n",
                op_dyn.get_opid(),
                RegionSuccessor::Region(region).disp(ctx),
                iface.is_repetitive_region(ctx, region)
            );
        }
    }
    summary
}

#[test]
fn test_for_op_to_llvm_conversion() {
    init_env_logger_for_tests!();
    let ctx = &mut Context::new();

    let input_ir = r#"
            builtin.module @test_module {
              ^entry():
                llvm.func @test_for: llvm.func <builtin.fp32 () variadic = false> [] {
                  ^entry():
                    c0 = index.constant <index.constant 0> : index.index;
                    c2 = index.constant <index.constant 2> : index.index;
                    c3 = index.constant <index.constant 3> : index.index;
                    c4 = index.constant <index.constant 4> : index.index;
                    c6 = index.mul c2, c3 : index.index;
                    c10 = index.add c6, c4 : index.index;
                    c5 = index.divu c10, c2 : index.index;
                    ub = index.minu c10, c5 : index.index;
                    c1 = index.constant <index.constant 1> : index.index;
                    init = builtin.constant <builtin.single 1.0> : builtin.fp32;
                    inc = builtin.constant <builtin.single 3.5> : builtin.fp32;
                    
                    result = cf.for c0 to ub step c1 (init) {
                        ^entry(iv : index.index, iter_arg : builtin.fp32):
                            next = llvm.fadd <FAST> iter_arg, inc : builtin.fp32;
                            cf.yield next
                    };

                    llvm.return result
                };
                llvm.func @test_addi: llvm.func <builtin.integer i32 (builtin.integer i32, builtin.integer i32) variadic = false> [] {
                  ^entry(a : builtin.integer i32, b : builtin.integer i32):
                    s = arith.addi a, b : builtin.integer i32;
                    llvm.return s
                }
            }
            "#;

    let state_stream = state_stream_from_iterator(
        input_ir.chars(),
        parsable::State::new(ctx, location::Source::InMemory),
    );
    let parsed = spaced(Operation::top_level_parser())
        .parse(state_stream)
        .map(|(op, _)| op)
        .map_err(|err| input_error_noloc!(err));

    let parsed_op = parsed.expect_ok(ctx);
    let module_op = Operation::get_op::<ModuleOp>(parsed_op, ctx).unwrap();
    verify_op(&module_op, ctx).expect_ok(ctx);

    apply_dialect_conversion(ctx, &mut CFToLLVM, parsed_op).expect_ok(ctx);
    verify_op(&module_op, ctx).expect_ok(ctx);

    let print_parsed = format!("{}", module_op.get_operation().disp(ctx));
    expect![[r#"
        builtin.module @test_module 
        {
          ^entry_block1v1() !0:
            llvm.func @test_for: llvm.func <builtin.fp32 () variadic = false>
              [] 
            {
              ^entry_block2v1() !1:
                c0_v32 = llvm.constant <builtin.integer <0: i64>> : builtin.integer i64 !2;
                c2_v22 = llvm.constant <builtin.integer <2: i64>> : builtin.integer i64 !3;
                c3_v23 = llvm.constant <builtin.integer <3: i64>> : builtin.integer i64 !4;
                c4_v25 = llvm.constant <builtin.integer <4: i64>> : builtin.integer i64 !5;
                c6_v24 = llvm.mul c2_v22, c3_v23 <{nsw=false,nuw=false}>: builtin.integer i64 !6;
                c10_v26 = llvm.add c6_v24, c4_v25 <{nsw=false,nuw=false}>: builtin.integer i64 !7;
                c5_v27 = llvm.udiv c10_v26, c2_v22 : builtin.integer i64 !8;
                ub_v28 = llvm.call_intrinsic @"llvm.umin.i64" (c10_v26, c5_v27) : llvm.func <builtin.integer i64(builtin.integer i64, builtin.integer i64) variadic = false> !9;
                c1_v33 = llvm.constant <builtin.integer <1: i64>> : builtin.integer i64 !10;
                init_v30 = llvm.constant <builtin.single 1> : builtin.fp32  !11;
                inc_v31 = llvm.constant <builtin.single 3.5> : builtin.fp32  !12;
                llvm.br ^for_op_header_block6v1(c0_v32, init_v30)

              ^for_op_header_block6v1(v34: builtin.integer i64, result_v35: builtin.fp32 ) !13:
                v36 = llvm.icmp v34 <ULT> ub_v28 : builtin.integer i1;
                llvm.cond_br if v36 ^entry_block3v1(v34, result_v35) else ^entry_split_block5v1()

              ^entry_block3v1(iv_v12: builtin.integer i64, iter_arg_v13: builtin.fp32 ) !14:
                next_v14 = llvm.fadd <NNAN | NINF | NSZ | ARCP | CONTRACT | AFN | REASSOC> iter_arg_v13, inc_v31 : builtin.fp32  !15;
                v37 = llvm.add iv_v12, c1_v33 <{nsw=false,nuw=false}>: builtin.integer i64;
                llvm.br ^for_op_header_block6v1(v37, next_v14)

              ^entry_split_block5v1():
                llvm.return result_v35 !16
            } !17;
            llvm.func @test_addi: llvm.func <builtin.integer i32(builtin.integer i32, builtin.integer i32) variadic = false>
              [] 
            {
              ^entry_block4v1(a_v15: builtin.integer i32, b_v16: builtin.integer i32) !18:
                s_v38 = llvm.add a_v15, b_v16 <{nsw=false,nuw=false}>: builtin.integer i32 !19;
                llvm.return s_v38 !20
            } !21
        } !22

        outlined_attributes:
        !0 = @[<in-memory>: line: 3, column: 15], []
        !1 = @[<in-memory>: line: 5, column: 19], []
        !2 = @[<in-memory>: line: 6, column: 21], [builtin_given_names = builtin.given_names [c0]]
        !3 = @[<in-memory>: line: 7, column: 21], [builtin_given_names = builtin.given_names [c2]]
        !4 = @[<in-memory>: line: 8, column: 21], [builtin_given_names = builtin.given_names [c3]]
        !5 = @[<in-memory>: line: 9, column: 21], [builtin_given_names = builtin.given_names [c4]]
        !6 = @[<in-memory>: line: 10, column: 21], [builtin_given_names = builtin.given_names [c6]]
        !7 = @[<in-memory>: line: 11, column: 21], [builtin_given_names = builtin.given_names [c10]]
        !8 = @[<in-memory>: line: 12, column: 21], [builtin_given_names = builtin.given_names [c5]]
        !9 = @[<in-memory>: line: 13, column: 21], [builtin_given_names = builtin.given_names [ub]]
        !10 = @[<in-memory>: line: 14, column: 21], [builtin_given_names = builtin.given_names [c1]]
        !11 = @[<in-memory>: line: 15, column: 21], [builtin_given_names = builtin.given_names [init]]
        !12 = @[<in-memory>: line: 16, column: 21], [builtin_given_names = builtin.given_names [inc]]
        !13 = @[<in-memory>: line: 18, column: 21], [builtin_given_names = builtin.given_names [?, result]]
        !14 = @[<in-memory>: line: 19, column: 25], [builtin_given_names = builtin.given_names [iv, iter_arg]]
        !15 = @[<in-memory>: line: 20, column: 29], [builtin_given_names = builtin.given_names [next]]
        !16 = @[<in-memory>: line: 24, column: 21], []
        !17 = @[<in-memory>: line: 4, column: 17], []
        !18 = @[<in-memory>: line: 27, column: 19], [builtin_given_names = builtin.given_names [a, b]]
        !19 = @[<in-memory>: line: 28, column: 21], [builtin_given_names = builtin.given_names [s]]
        !20 = @[<in-memory>: line: 29, column: 21], []
        !21 = @[<in-memory>: line: 26, column: 17], []
        !22 = @[<in-memory>: line: 2, column: 13], []
    "#]].assert_eq(&print_parsed);

    let llvm_ctx = LLVMContext::default();
    let llvm_ir =
        pliron_llvm::to_llvm_ir::convert_module(ctx, &llvm_ctx, module_op, Default::default())
            .expect_ok(ctx);
    llvm_ir
        .verify()
        .inspect_err(|e| println!("LLVM-IR verification failed: {}", e))
        .unwrap();

    expect![[r#"
        ; ModuleID = 'test_module'
        source_filename = "test_module"

        define float @test_for() {
        entry_block2v1:
          %ub_v28 = call i64 @llvm.umin.i64(i64 10, i64 5)
          br label %for_op_header_block6v1

        for_op_header_block6v1:                           ; preds = %entry_block3v1, %entry_block2v1
          %v34 = phi i64 [ 0, %entry_block2v1 ], [ %v37, %entry_block3v1 ]
          %result_v35 = phi float [ 1.000000e+00, %entry_block2v1 ], [ %next_v14, %entry_block3v1 ]
          %v36 = icmp ult i64 %v34, %ub_v28
          br i1 %v36, label %entry_block3v1, label %entry_split_block5v1

        entry_block3v1:                                   ; preds = %for_op_header_block6v1
          %iv_v12 = phi i64 [ %v34, %for_op_header_block6v1 ]
          %iter_arg_v13 = phi float [ %result_v35, %for_op_header_block6v1 ]
          %next_v14 = fadd fast float %iter_arg_v13, 3.500000e+00
          %v37 = add i64 %iv_v12, 1
          br label %for_op_header_block6v1

        entry_split_block5v1:                             ; preds = %for_op_header_block6v1
          ret float %result_v35
        }

        define i32 @test_addi(i32 %0, i32 %1) {
        entry_block4v1:
          %s_v38 = add i32 %0, %1
          ret i32 %s_v38
        }

        ; Function Attrs: nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none)
        declare i64 @llvm.umin.i64(i64, i64) #0

        attributes #0 = { nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none) }
    "#]]
    .assert_eq(&llvm_ir.to_string());

    // Let's try and execute this function
    let jit = SimpleJIT::new(llvm_ctx, llvm_ir).expect("Failed to create JIT");
    let f =
        unsafe { jit.lookup_symbol::<fn() -> f32>("test_for") }.expect("Failed to lookup symbol");
    let result = f();
    assert_eq!(result, 18.5);

    // SAFETY: the signature matches `define i32 @test_addi(i32, i32)` above.
    let addi = unsafe { jit.lookup_symbol::<fn(i32, i32) -> i32>("test_addi") }
        .expect("Failed to lookup symbol");
    assert_eq!(addi(2, 3), 5, "`arith.addi` must add 2 and 3");
    assert_eq!(
        addi(i32::MAX, 1),
        i32::MIN,
        "`i32::MAX + 1` must wrap to `i32::MIN`"
    );
}

// Test [NDForOp] to LLVM conversion with multiple loop dimensions.
#[test]
fn test_ndfor_op_to_llvm_conversion() {
    init_env_logger_for_tests!();
    let ctx = &mut Context::new();

    let input_ir = r#"
            builtin.module @test_module {
              ^entry():
                llvm.func @test_ndfor: llvm.func <builtin.fp32 () variadic = false> [] {
                  ^entry():
                    c0 = index.constant <index.constant 0> : index.index;
                    c10 = index.constant <index.constant 10> : index.index;
                    c11 = index.constant <index.constant 11> : index.index;
                    c1 = index.constant <index.constant 1> : index.index;
                    c1_0 = builtin.constant <builtin.integer <1: i64>> : builtin.integer i64;
                    accum = llvm.alloca [builtin.fp32 x c1_0] : llvm.ptr(0);
                    f0 = builtin.constant <builtin.single 0.0> : builtin.fp32;
                    f1 = builtin.constant <builtin.single 1.5> : builtin.fp32;
                    llvm.store *accum <- f0;

                    cf.nd_for [c0, c0] to [c10, c11] step [c1, c1] {
                        ^entry(i : index.index, j : index.index):
                            accum_val = llvm.load accum : builtin.fp32;
                            sum = llvm.fadd <FAST> accum_val, f1 : builtin.fp32;
                            llvm.store *accum <- sum;
                            cf.yield
                    };

                    cf.nd_for [] to [] step [] {
                        ^entry():
                            once_val = llvm.load accum : builtin.fp32;
                            once_sum = llvm.fadd <FAST> once_val, f1 : builtin.fp32;
                            llvm.store *accum <- once_sum;
                            cf.yield
                    };
                    
                    result = llvm.load accum : builtin.fp32;
                    llvm.return result
                }
            }
            "#;

    let state_stream = state_stream_from_iterator(
        input_ir.chars(),
        parsable::State::new(ctx, location::Source::InMemory),
    );
    let parsed = spaced(Operation::top_level_parser())
        .parse(state_stream)
        .map(|(op, _)| op)
        .map_err(|err| input_error_noloc!(err));

    let parsed_op = parsed.expect_ok(ctx);
    let module_op = Operation::get_op::<ModuleOp>(parsed_op, ctx).unwrap();
    verify_op(&module_op, ctx).expect_ok(ctx);

    // The induction variables must not be receivers.
    expect![[r#"
        cf.nd_for: parent -> region 0: [], reads: []
        cf.nd_for: parent -> after: [], reads: []
        cf.nd_for: cf.yield  -> region 0: [], reads: [c10_v1, c11_v2, c1_v3, c1_v3]
        cf.nd_for: cf.yield  -> after: [], reads: [c10_v1, c11_v2, c1_v3, c1_v3]
        cf.nd_for: region 0 successors: [region 0], repetitive: true
        cf.nd_for: parent -> region 0: [], reads: []
        cf.nd_for: cf.yield  -> after: [], reads: []
        cf.nd_for: region 0 successors: [], repetitive: false
    "#]]
    .assert_eq(&region_edges_summary(ctx, parsed_op));

    apply_dialect_conversion(ctx, &mut CFToLLVM, parsed_op).expect_ok(ctx);
    verify_op(&module_op, ctx).expect_ok(ctx);

    let print_parsed = format!("{}", module_op.get_operation().disp(ctx));
    expect![[r#"
        builtin.module @test_module 
        {
          ^entry_block1v1() !0:
            llvm.func @test_ndfor: llvm.func <builtin.fp32 () variadic = false>
              [] 
            {
              ^entry_block2v1() !1:
                c0_v22 = llvm.constant <builtin.integer <0: i64>> : builtin.integer i64 !2;
                c10_v23 = llvm.constant <builtin.integer <10: i64>> : builtin.integer i64 !3;
                c11_v24 = llvm.constant <builtin.integer <11: i64>> : builtin.integer i64 !4;
                c1_v25 = llvm.constant <builtin.integer <1: i64>> : builtin.integer i64 !5;
                c1_0_v19 = llvm.constant <builtin.integer <1: i64>> : builtin.integer i64 !6;
                accum_v5 = llvm.alloca [builtin.fp32  x c1_0_v19]  : llvm.ptr (0) !7;
                f0_v20 = llvm.constant <builtin.single 0> : builtin.fp32  !8;
                f1_v21 = llvm.constant <builtin.single 1.5> : builtin.fp32  !9;
                llvm.store *accum_v5 <- f0_v20  !10;
                llvm.br ^for_op_header_block9v1(c0_v22)

              ^for_op_header_block9v1(v31: builtin.integer i64) !11:
                v32 = llvm.icmp v31 <ULT> c10_v23 : builtin.integer i1;
                llvm.cond_br if v32 ^entry_block6v1(v31) else ^entry_split_block8v1()

              ^entry_block6v1(iv_v27: builtin.integer i64) !12:
                llvm.br ^for_op_header_block7v1(c0_v22)

              ^for_op_header_block7v1(v28: builtin.integer i64):
                v29 = llvm.icmp v28 <ULT> c11_v24 : builtin.integer i1;
                llvm.cond_br if v29 ^entry_block5v1(v28) else ^entry_split_block4v3()

              ^entry_block5v1(iv_v26: builtin.integer i64) !13:
                llvm.br ^entry_block3v1(iv_v27, iv_v26)

              ^entry_block3v1(i_v8: builtin.integer i64, j_v9: builtin.integer i64) !14:
                accum_val_v10 = llvm.load accum_v5  : builtin.fp32  !15;
                sum_v11 = llvm.fadd <NNAN | NINF | NSZ | ARCP | CONTRACT | AFN | REASSOC> accum_val_v10, f1_v21 : builtin.fp32  !16;
                llvm.store *accum_v5 <- sum_v11  !17;
                v30 = llvm.add iv_v26, c1_v25 <{nsw=false,nuw=false}>: builtin.integer i64;
                llvm.br ^for_op_header_block7v1(v30)

              ^entry_split_block4v3():
                v33 = llvm.add iv_v27, c1_v25 <{nsw=false,nuw=false}>: builtin.integer i64;
                llvm.br ^for_op_header_block9v1(v33)

              ^entry_split_block8v1():
                once_val_v12 = llvm.load accum_v5  : builtin.fp32  !18;
                once_sum_v13 = llvm.fadd <NNAN | NINF | NSZ | ARCP | CONTRACT | AFN | REASSOC> once_val_v12, f1_v21 : builtin.fp32  !19;
                llvm.store *accum_v5 <- once_sum_v13  !20;
                result_v14 = llvm.load accum_v5  : builtin.fp32  !21;
                llvm.return result_v14 !22
            } !23
        } !24

        outlined_attributes:
        !0 = @[<in-memory>: line: 3, column: 15], []
        !1 = @[<in-memory>: line: 5, column: 19], []
        !2 = @[<in-memory>: line: 6, column: 21], [builtin_given_names = builtin.given_names [c0]]
        !3 = @[<in-memory>: line: 7, column: 21], [builtin_given_names = builtin.given_names [c10]]
        !4 = @[<in-memory>: line: 8, column: 21], [builtin_given_names = builtin.given_names [c11]]
        !5 = @[<in-memory>: line: 9, column: 21], [builtin_given_names = builtin.given_names [c1]]
        !6 = @[<in-memory>: line: 10, column: 21], [builtin_given_names = builtin.given_names [c1_0]]
        !7 = @[<in-memory>: line: 11, column: 21], [builtin_given_names = builtin.given_names [accum]]
        !8 = @[<in-memory>: line: 12, column: 21], [builtin_given_names = builtin.given_names [f0]]
        !9 = @[<in-memory>: line: 13, column: 21], [builtin_given_names = builtin.given_names [f1]]
        !10 = @[<in-memory>: line: 14, column: 21], []
        !11 = @[<in-memory>: line: 16, column: 21], []
        !12 = [builtin_given_names = builtin.given_names [iv]]
        !13 = [builtin_given_names = builtin.given_names [iv]]
        !14 = @[<in-memory>: line: 17, column: 25], [builtin_given_names = builtin.given_names [i, j]]
        !15 = @[<in-memory>: line: 18, column: 29], [builtin_given_names = builtin.given_names [accum_val]]
        !16 = @[<in-memory>: line: 19, column: 29], [builtin_given_names = builtin.given_names [sum]]
        !17 = @[<in-memory>: line: 20, column: 29], []
        !18 = @[<in-memory>: line: 26, column: 29], [builtin_given_names = builtin.given_names [once_val]]
        !19 = @[<in-memory>: line: 27, column: 29], [builtin_given_names = builtin.given_names [once_sum]]
        !20 = @[<in-memory>: line: 28, column: 29], []
        !21 = @[<in-memory>: line: 32, column: 21], [builtin_given_names = builtin.given_names [result]]
        !22 = @[<in-memory>: line: 33, column: 21], []
        !23 = @[<in-memory>: line: 4, column: 17], []
        !24 = @[<in-memory>: line: 2, column: 13], []
    "#]].assert_eq(&print_parsed);

    let llvm_ctx = LLVMContext::default();
    let llvm_ir =
        pliron_llvm::to_llvm_ir::convert_module(ctx, &llvm_ctx, module_op, Default::default())
            .expect_ok(ctx);
    llvm_ir
        .verify()
        .inspect_err(|e| println!("LLVM-IR verification failed: {}", e))
        .unwrap();

    expect![[r#"
        ; ModuleID = 'test_module'
        source_filename = "test_module"

        define float @test_ndfor() {
        entry_block2v1:
          %accum_v5 = alloca float, i64 1, align 4
          store float 0.000000e+00, ptr %accum_v5, align 4
          br label %for_op_header_block9v1

        for_op_header_block9v1:                           ; preds = %entry_split_block4v3, %entry_block2v1
          %v31 = phi i64 [ 0, %entry_block2v1 ], [ %v33, %entry_split_block4v3 ]
          %v32 = icmp ult i64 %v31, 10
          br i1 %v32, label %entry_block6v1, label %entry_split_block8v1

        entry_block6v1:                                   ; preds = %for_op_header_block9v1
          %iv_v27 = phi i64 [ %v31, %for_op_header_block9v1 ]
          br label %for_op_header_block7v1

        for_op_header_block7v1:                           ; preds = %entry_block3v1, %entry_block6v1
          %v28 = phi i64 [ 0, %entry_block6v1 ], [ %v30, %entry_block3v1 ]
          %v29 = icmp ult i64 %v28, 11
          br i1 %v29, label %entry_block5v1, label %entry_split_block4v3

        entry_block5v1:                                   ; preds = %for_op_header_block7v1
          %iv_v26 = phi i64 [ %v28, %for_op_header_block7v1 ]
          br label %entry_block3v1

        entry_block3v1:                                   ; preds = %entry_block5v1
          %i_v8 = phi i64 [ %iv_v27, %entry_block5v1 ]
          %j_v9 = phi i64 [ %iv_v26, %entry_block5v1 ]
          %accum_val_v10 = load float, ptr %accum_v5, align 4
          %sum_v11 = fadd fast float %accum_val_v10, 1.500000e+00
          store float %sum_v11, ptr %accum_v5, align 4
          %v30 = add i64 %iv_v26, 1
          br label %for_op_header_block7v1

        entry_split_block4v3:                             ; preds = %for_op_header_block7v1
          %v33 = add i64 %iv_v27, 1
          br label %for_op_header_block9v1

        entry_split_block8v1:                             ; preds = %for_op_header_block9v1
          %once_val_v12 = load float, ptr %accum_v5, align 4
          %once_sum_v13 = fadd fast float %once_val_v12, 1.500000e+00
          store float %once_sum_v13, ptr %accum_v5, align 4
          %result_v14 = load float, ptr %accum_v5, align 4
          ret float %result_v14
        }
    "#]].assert_eq(&llvm_ir.to_string());

    // Let's try and execute this function
    let jit = SimpleJIT::new(llvm_ctx, llvm_ir).expect("Failed to create JIT");
    let f =
        unsafe { jit.lookup_symbol::<fn() -> f32>("test_ndfor") }.expect("Failed to lookup symbol");
    let result = f();
    // The 2-D loop must add 1.5 for each of its 10 * 11 = 110 iterations,
    // and the 0-D loop must add 1.5 once. That's a total of 111 * 1.5 = 166.5.
    assert_eq!(result, 166.5);
}

// A nested [ForOp]'s `iter_args_init` may itself be an argument of the
// enclosing (outer) `ForOp`'s entry block, which is still being parsed at
// that point. The inner op's result type must still be resolved correctly.
#[test]
fn test_nested_for_op_iter_arg_result_type() {
    init_env_logger_for_tests!();
    let ctx = &mut Context::new();

    let input_ir = r#"
      builtin.module @test_module {
        ^entry():
          llvm.func @test_nested_for: llvm.func <builtin.fp32 () variadic = false> [] {
            ^entry():
              c0 = index.constant <index.constant 0> : index.index;
              c10 = index.constant <index.constant 10> : index.index;
              c1 = index.constant <index.constant 1> : index.index;
              init = builtin.constant <builtin.single 1.0> : builtin.fp32;
              inc = builtin.constant <builtin.single 3.5> : builtin.fp32;

              outer = cf.for c0 to c10 step c1 (init) {
                ^entry(iv : index.index, iter_arg : builtin.fp32):
                    inner = cf.for c0 to c10 step c1 (iter_arg) {
                        ^entry(iv2 : index.index, iter_arg2 : builtin.fp32):
                            next2 = llvm.fadd <FAST> iter_arg2, inc : builtin.fp32;
                            cf.yield next2
                    };
                    cf.yield inner
              };

              llvm.return outer
          }
      }
      "#;

    let state_stream = state_stream_from_iterator(
        input_ir.chars(),
        parsable::State::new(ctx, location::Source::InMemory),
    );
    let parsed = spaced(Operation::top_level_parser())
        .parse(state_stream)
        .map(|(op, _)| op)
        .map_err(|err| input_error_noloc!(err));

    let parsed_op = parsed.expect_ok(ctx);
    let module_op = Operation::get_op::<ModuleOp>(parsed_op, ctx).unwrap();

    expect![[r#"
        builtin.module @test_module 
        {
          ^entry_block1v1() !0:
            llvm.func @test_nested_for: llvm.func <builtin.fp32 () variadic = false>
              [] 
            {
              ^entry_block2v1() !1:
                c0_v0 = index.constant <index.constant 0> : index.index  !2;
                c10_v1 = index.constant <index.constant 10> : index.index  !3;
                c1_v2 = index.constant <index.constant 1> : index.index  !4;
                init_v3 = builtin.constant <builtin.single 1> : builtin.fp32  !5;
                inc_v4 = builtin.constant <builtin.single 3.5> : builtin.fp32  !6;
                outer_v5 = cf.for c0_v0 to c10_v1 step c1_v2 (init_v3) 
                {
                  ^entry_block3v1(iv_v6: index.index , iter_arg_v7: builtin.fp32 ) !7:
                    inner_v8 = cf.for c0_v0 to c10_v1 step c1_v2 (iter_arg_v7) 
                    {
                      ^entry_block4v1(iv2_v9: index.index , iter_arg2_v10: builtin.fp32 ) !8:
                        next2_v11 = llvm.fadd <NNAN | NINF | NSZ | ARCP | CONTRACT | AFN | REASSOC> iter_arg2_v10, inc_v4 : builtin.fp32  !9;
                        cf.yield next2_v11 !10
                    }
         !11;
                    cf.yield inner_v8 !12
                }
         !13;
                llvm.return outer_v5 !14
            } !15
        }"#]].assert_eq(&module_op.disp(ctx).to_string());

    verify_op(&module_op, ctx).expect_ok(ctx);
}

// [ForOp] and [NDForOp] bodies must be a single block: verify must reject a
// body region with more than one block.
#[test]
fn test_for_op_multi_block_body_rejected() {
    init_env_logger_for_tests!();
    let ctx = &mut Context::new();

    let input_ir = r#"
            builtin.module @test_module {
              ^entry():
                llvm.func @test_for: llvm.func <builtin.fp32 () variadic = false> [] {
                  ^entry():
                    c0 = index.constant <index.constant 0> : index.index;
                    c10 = index.constant <index.constant 10> : index.index;
                    c1 = index.constant <index.constant 1> : index.index;
                    init = builtin.constant <builtin.single 1.0> : builtin.fp32;

                    result = cf.for c0 to c10 step c1 (init) {
                        ^entry(iv : index.index, iter_arg : builtin.fp32):
                            cf.br ^second(iter_arg)
                        ^second(a : builtin.fp32):
                            cf.yield a
                    };

                    llvm.return result
                }
            }
            "#;

    let state_stream = state_stream_from_iterator(
        input_ir.chars(),
        parsable::State::new(ctx, location::Source::InMemory),
    );
    let parsed = spaced(Operation::top_level_parser())
        .parse(state_stream)
        .map(|(op, _)| op)
        .map_err(|err| input_error_noloc!(err));

    let parsed_op = parsed.expect_ok(ctx);
    let module_op = Operation::get_op::<ModuleOp>(parsed_op, ctx).unwrap();

    let err = verify_op(&module_op, ctx).unwrap_err();
    err.err
        .downcast_ref::<SingleBlockRegionVerifyErr>()
        .unwrap();
}

#[test]
fn test_execute_region_op_to_llvm_conversion() {
    init_env_logger_for_tests!();
    let ctx = &mut Context::new();

    let input_ir = r#"
      builtin.module @test_module {
        ^entry():
          llvm.func @test_execute_region: llvm.func <builtin.fp32 () variadic = false> [] {
            ^entry():
              c0 = index.constant <index.constant 0> : index.index;
              c10 = index.constant <index.constant 10> : index.index;
              c1 = index.constant <index.constant 1> : index.index;
              init = builtin.constant <builtin.single 1.0> : builtin.fp32;
              inc = builtin.constant <builtin.single 3.5> : builtin.fp32;
              result = cf.for c0 to c10 step c1 (init) {
                  ^entry(iv : index.index, iter_arg : builtin.fp32):
                      next = cf.execute_region -> (builtin.fp32) {
                          ^entry():
                              tmp = llvm.fadd <FAST> iter_arg, inc : builtin.fp32;
                              cf.br ^exit(tmp)
                          ^exit(v : builtin.fp32):
                              cf.yield v
                      };
                      cf.yield next
              };
              llvm.return result
          }
      }
      "#;

    let state_stream = state_stream_from_iterator(
        input_ir.chars(),
        parsable::State::new(ctx, location::Source::InMemory),
    );
    let parsed = spaced(Operation::top_level_parser())
        .parse(state_stream)
        .map(|(op, _)| op)
        .map_err(|err| input_error_noloc!(err));

    let parsed_op = parsed.expect_ok(ctx);
    let module_op = Operation::get_op::<ModuleOp>(parsed_op, ctx).unwrap();
    verify_op(&module_op, ctx).expect_ok(ctx);

    // The init and yield values must flow into the loop-carried variable and the result,
    // and no value into the induction variable.
    expect![[r#"
        cf.for: parent -> region 0: [init_v3 -> iter_arg_v7], reads: []
        cf.for: parent -> after: [init_v3 -> result_v5], reads: []
        cf.for: cf.yield next_v8 -> region 0: [next_v8 -> iter_arg_v7], reads: [c10_v1, c1_v2]
        cf.for: cf.yield next_v8 -> after: [next_v8 -> result_v5], reads: [c10_v1, c1_v2]
        cf.for: region 0 successors: [region 0], repetitive: true
        cf.execute_region: parent -> region 0: [], reads: []
        cf.execute_region: cf.yield v_v10 -> after: [v_v10 -> next_v8], reads: []
        cf.execute_region: region 0 successors: [], repetitive: false
    "#]]
    .assert_eq(&region_edges_summary(ctx, parsed_op));

    apply_dialect_conversion(ctx, &mut CFToLLVM, parsed_op).expect_ok(ctx);

    expect![[r#"
        builtin.module @test_module 
        {
          ^entry_block1v1() !0:
            llvm.func @test_execute_region: llvm.func <builtin.fp32 () variadic = false>
              [] 
            {
              ^entry_block2v1() !1:
                c0_v16 = llvm.constant <builtin.integer <0: i64>> : builtin.integer i64 !2;
                c10_v17 = llvm.constant <builtin.integer <10: i64>> : builtin.integer i64 !3;
                c1_v18 = llvm.constant <builtin.integer <1: i64>> : builtin.integer i64 !4;
                init_v14 = llvm.constant <builtin.single 1> : builtin.fp32  !5;
                inc_v15 = llvm.constant <builtin.single 3.5> : builtin.fp32  !6;
                llvm.br ^for_op_header_block7v1(c0_v16, init_v14)

              ^for_op_header_block7v1(v19: builtin.integer i64, result_v20: builtin.fp32 ) !7:
                v21 = llvm.icmp v19 <ULT> c10_v17 : builtin.integer i1;
                llvm.cond_br if v21 ^entry_block3v1(v19, result_v20) else ^entry_split_block5v3()

              ^entry_block3v1(iv_v6: builtin.integer i64, iter_arg_v7: builtin.fp32 ) !8:
                llvm.br ^entry_block4v1()

              ^entry_block4v1() !9:
                tmp_v9 = llvm.fadd <NNAN | NINF | NSZ | ARCP | CONTRACT | AFN | REASSOC> iter_arg_v7, inc_v15 : builtin.fp32  !10;
                llvm.br ^exit_block6v1(tmp_v9) !11

              ^exit_block6v1(v_v10: builtin.fp32 ) !12:
                llvm.br ^entry_split_block8v1(v_v10)

              ^entry_split_block8v1(next_v23: builtin.fp32 ) !13:
                v22 = llvm.add iv_v6, c1_v18 <{nsw=false,nuw=false}>: builtin.integer i64;
                llvm.br ^for_op_header_block7v1(v22, next_v23)

              ^entry_split_block5v3():
                llvm.return result_v20 !14
            } !15
        }"#]].assert_eq(&module_op.disp(ctx).to_string());
    verify_op(&module_op, ctx).expect_ok(ctx);

    let llvm_ctx = LLVMContext::default();
    let llvm_ir =
        pliron_llvm::to_llvm_ir::convert_module(ctx, &llvm_ctx, module_op, Default::default())
            .expect_ok(ctx);
    llvm_ir
        .verify()
        .inspect_err(|e| println!("LLVM-IR verification failed: {}", e))
        .unwrap();

    let jit = SimpleJIT::new(llvm_ctx, llvm_ir).expect("Failed to create JIT");
    let f = unsafe { jit.lookup_symbol::<fn() -> f32>("test_execute_region") }
        .expect("Failed to lookup symbol");
    let result = f();
    assert_eq!(result, 36.0);
}

// A non-exit block of a [YieldingRegions] op (here, a [ExecuteRegionOp]) must end
// with a terminator implementing `BranchOpInterface`.
#[test]
fn test_execute_region_op_non_branch_terminator_rejected() {
    init_env_logger_for_tests!();
    let ctx = &mut Context::new();

    let input_ir = r#"
      builtin.module @test_module {
        ^entry():
          llvm.func @test_execute_region: llvm.func <builtin.fp32 () variadic = false> [] {
            ^entry():
              inc = builtin.constant <builtin.single 3.5> : builtin.fp32;
              next = cf.execute_region -> (builtin.fp32) {
                  ^entry():
                      llvm.return inc
                  ^exit(v : builtin.fp32):
                      cf.yield v
              };
              llvm.return next
          }
      }
      "#;

    let state_stream = state_stream_from_iterator(
        input_ir.chars(),
        parsable::State::new(ctx, location::Source::InMemory),
    );
    let parsed = spaced(Operation::top_level_parser())
        .parse(state_stream)
        .map(|(op, _)| op)
        .map_err(|err| input_error_noloc!(err));

    let parsed_op = parsed.expect_ok(ctx);
    let module_op = Operation::get_op::<ModuleOp>(parsed_op, ctx).unwrap();

    let err = verify_op(&module_op, ctx).unwrap_err();
    let err = err.err.downcast_ref::<YieldingRegionsVerifyErr>().unwrap();
    assert!(matches!(
        err,
        YieldingRegionsVerifyErr::NonExitBlockBadTerminator
    ));
}

// `cf.cond_br` round-trips through parsing/printing and lowers to `llvm.cond_br`,
// branching to the correct target block with the correct forwarded operand.
#[test]
fn test_cond_br_op_to_llvm_conversion() {
    init_env_logger_for_tests!();
    let ctx = &mut Context::new();

    let input_ir = r#"
        builtin.module @test_module {
          ^entry():
            llvm.func @test_cond_br: llvm.func <builtin.fp32 () variadic = false> [] {
                ^entry():
                    zero = builtin.constant <builtin.integer <0: i64>> : builtin.integer i64;
                    one = builtin.constant <builtin.integer <1: i64>> : builtin.integer i64;
                    cond = llvm.icmp zero <ULT> one : builtin.integer i1;
                    true_val = builtin.constant <builtin.single 1.0> : builtin.fp32;
                    false_val = builtin.constant <builtin.single 2.0> : builtin.fp32;
                    cf.cond_br if cond ^true_blk(true_val) else ^false_blk(false_val)
                ^true_blk(x : builtin.fp32):
                    llvm.return x
                ^false_blk(y : builtin.fp32):
                    llvm.return y
            }
        }
        "#;

    let state_stream = state_stream_from_iterator(
        input_ir.chars(),
        parsable::State::new(ctx, location::Source::InMemory),
    );
    let parsed = spaced(Operation::top_level_parser())
        .parse(state_stream)
        .map(|(op, _)| op)
        .map_err(|err| input_error_noloc!(err));

    let parsed_op = parsed.expect_ok(ctx);
    let module_op = Operation::get_op::<ModuleOp>(parsed_op, ctx).unwrap();
    verify_op(&module_op, ctx).expect_ok(ctx);

    apply_dialect_conversion(ctx, &mut CFToLLVM, parsed_op).expect_ok(ctx);

    expect![[r#"
        builtin.module @test_module 
        {
          ^entry_block1v1() !0:
            llvm.func @test_cond_br: llvm.func <builtin.fp32 () variadic = false>
              [] 
            {
              ^entry_block2v1() !1:
                zero_v7 = llvm.constant <builtin.integer <0: i64>> : builtin.integer i64 !2;
                one_v8 = llvm.constant <builtin.integer <1: i64>> : builtin.integer i64 !3;
                cond_v2 = llvm.icmp zero_v7 <ULT> one_v8 : builtin.integer i1 !4;
                true_val_v9 = llvm.constant <builtin.single 1> : builtin.fp32  !5;
                false_val_v10 = llvm.constant <builtin.single 2> : builtin.fp32  !6;
                llvm.cond_br if cond_v2 ^true_blk_block5v1(true_val_v9) else ^false_blk_block3v3(false_val_v10) !7

              ^true_blk_block5v1(x_v5: builtin.fp32 ) !8:
                llvm.return x_v5 !9

              ^false_blk_block3v3(y_v6: builtin.fp32 ) !10:
                llvm.return y_v6 !11
            } !12
        }"#]]
    .assert_eq(&module_op.disp(ctx).to_string());
    verify_op(&module_op, ctx).expect_ok(ctx);

    let llvm_ctx = LLVMContext::default();
    let llvm_ir =
        pliron_llvm::to_llvm_ir::convert_module(ctx, &llvm_ctx, module_op, Default::default())
            .expect_ok(ctx);
    llvm_ir
        .verify()
        .inspect_err(|e| println!("LLVM-IR verification failed: {}", e))
        .unwrap();

    let jit = SimpleJIT::new(llvm_ctx, llvm_ir).expect("Failed to create JIT");
    let f = unsafe { jit.lookup_symbol::<fn() -> f32>("test_cond_br") }
        .expect("Failed to lookup symbol");
    let result = f();
    // 0 < 1 is true, so the `true_blk` branch (returning `true_val` == 1.0) is taken.
    assert_eq!(result, 1.0);
}

// `cf.if`, with an `else` region and a result
fn if_op_with_else_input_ir(cmp_true: bool) -> String {
    let predicate = if cmp_true { "ULT" } else { "UGT" };
    format!(
        r#"
        builtin.module @test_module {{
          ^entry():
            llvm.func @test_if: llvm.func <builtin.fp32 () variadic = false> [] {{
                ^entry():
                    zero = builtin.constant <builtin.integer <0: i64>> : builtin.integer i64;
                    one = builtin.constant <builtin.integer <1: i64>> : builtin.integer i64;
                    cond = llvm.icmp zero <{predicate}> one : builtin.integer i1;
                    true_val = builtin.constant <builtin.single 1.0> : builtin.fp32;
                    false_val = builtin.constant <builtin.single 2.0> : builtin.fp32;
                    result = cf.if cond -> (builtin.fp32) {{
                        ^entry():
                            cf.yield true_val
                    }} else {{
                        ^entry():
                            cf.yield false_val
                    }};
                    llvm.return result
            }}
        }}
        "#
    )
}

#[test]
fn test_if_op_with_else_to_llvm_conversion() {
    init_env_logger_for_tests!();
    let ctx = &mut Context::new();

    let input_ir = if_op_with_else_input_ir(true);

    let state_stream = state_stream_from_iterator(
        input_ir.chars(),
        parsable::State::new(ctx, location::Source::InMemory),
    );
    let parsed = spaced(Operation::top_level_parser())
        .parse(state_stream)
        .map(|(op, _)| op)
        .map_err(|err| input_error_noloc!(err));

    let parsed_op = parsed.expect_ok(ctx);
    let module_op = Operation::get_op::<ModuleOp>(parsed_op, ctx).unwrap();
    expect![[r#"
        builtin.module @test_module 
        {
          ^entry_block1v1() !0:
            llvm.func @test_if: llvm.func <builtin.fp32 () variadic = false>
              [] 
            {
              ^entry_block2v1() !1:
                zero_v0 = builtin.constant <builtin.integer <0: i64>> : builtin.integer i64 !2;
                one_v1 = builtin.constant <builtin.integer <1: i64>> : builtin.integer i64 !3;
                cond_v2 = llvm.icmp zero_v0 <ULT> one_v1 : builtin.integer i1 !4;
                true_val_v3 = builtin.constant <builtin.single 1> : builtin.fp32  !5;
                false_val_v4 = builtin.constant <builtin.single 2> : builtin.fp32  !6;
                result_v5 = cf.if cond_v2 -> (builtin.fp32 ) 
                {
                  ^entry_block3v1() !7:
                    cf.yield true_val_v3 !8
                } else 
                {
                  ^entry_block4v1() !9:
                    cf.yield false_val_v4 !10
                }
         !11;
                llvm.return result_v5 !12
            } !13
        }"#]]
    .assert_eq(&module_op.disp(ctx).to_string());
    verify_op(&module_op, ctx).expect_ok(ctx);

    // Each `yield` must pass its operand to the result.
    expect![[r#"
        cf.if: parent -> region 0: [], reads: []
        cf.if: parent -> region 1: [], reads: []
        cf.if: cf.yield true_val_v3 -> after: [true_val_v3 -> result_v5], reads: []
        cf.if: cf.yield false_val_v4 -> after: [false_val_v4 -> result_v5], reads: []
        cf.if: region 0 successors: [], repetitive: false
        cf.if: region 1 successors: [], repetitive: false
    "#]]
    .assert_eq(&region_edges_summary(ctx, parsed_op));

    apply_dialect_conversion(ctx, &mut CFToLLVM, parsed_op).expect_ok(ctx);

    expect![[r#"
        builtin.module @test_module 
        {
          ^entry_block1v1() !0:
            llvm.func @test_if: llvm.func <builtin.fp32 () variadic = false>
              [] 
            {
              ^entry_block2v1() !1:
                zero_v6 = llvm.constant <builtin.integer <0: i64>> : builtin.integer i64 !2;
                one_v7 = llvm.constant <builtin.integer <1: i64>> : builtin.integer i64 !3;
                cond_v2 = llvm.icmp zero_v6 <ULT> one_v7 : builtin.integer i1 !4;
                true_val_v8 = llvm.constant <builtin.single 1> : builtin.fp32  !5;
                false_val_v9 = llvm.constant <builtin.single 2> : builtin.fp32  !6;
                llvm.cond_br if cond_v2 ^entry_block3v1() else ^entry_block4v1()

              ^entry_block3v1() !7:
                llvm.br ^entry_split_block5v1(true_val_v8)

              ^entry_block4v1() !8:
                llvm.br ^entry_split_block5v1(false_val_v9)

              ^entry_split_block5v1(result_v10: builtin.fp32 ) !9:
                llvm.return result_v10 !10
            } !11
        }"#]]
    .assert_eq(&module_op.disp(ctx).to_string());
    verify_op(&module_op, ctx).expect_ok(ctx);

    let llvm_ctx = LLVMContext::default();
    let llvm_ir =
        pliron_llvm::to_llvm_ir::convert_module(ctx, &llvm_ctx, module_op, Default::default())
            .expect_ok(ctx);
    llvm_ir
        .verify()
        .inspect_err(|e| println!("LLVM-IR verification failed: {}", e))
        .unwrap();

    let jit = SimpleJIT::new(llvm_ctx, llvm_ir).expect("Failed to create JIT");
    let f =
        unsafe { jit.lookup_symbol::<fn() -> f32>("test_if") }.expect("Failed to lookup symbol");
    let result = f();
    // 0 < 1 is true, so the `then` region (yielding `true_val` == 1.0) is taken.
    assert_eq!(result, 1.0);
}

#[test]
fn test_if_op_with_else_false_branch_to_llvm_conversion() {
    init_env_logger_for_tests!();
    let ctx = &mut Context::new();

    let input_ir = if_op_with_else_input_ir(false);

    let state_stream = state_stream_from_iterator(
        input_ir.chars(),
        parsable::State::new(ctx, location::Source::InMemory),
    );
    let parsed = spaced(Operation::top_level_parser())
        .parse(state_stream)
        .map(|(op, _)| op)
        .map_err(|err| input_error_noloc!(err));

    let parsed_op = parsed.expect_ok(ctx);
    let module_op = Operation::get_op::<ModuleOp>(parsed_op, ctx).unwrap();
    verify_op(&module_op, ctx).expect_ok(ctx);

    apply_dialect_conversion(ctx, &mut CFToLLVM, parsed_op).expect_ok(ctx);
    verify_op(&module_op, ctx).expect_ok(ctx);

    let llvm_ctx = LLVMContext::default();
    let llvm_ir =
        pliron_llvm::to_llvm_ir::convert_module(ctx, &llvm_ctx, module_op, Default::default())
            .expect_ok(ctx);
    llvm_ir
        .verify()
        .inspect_err(|e| println!("LLVM-IR verification failed: {}", e))
        .unwrap();

    let jit = SimpleJIT::new(llvm_ctx, llvm_ir).expect("Failed to create JIT");
    let f =
        unsafe { jit.lookup_symbol::<fn() -> f32>("test_if") }.expect("Failed to lookup symbol");
    let result = f();
    // 0 > 1 is false, so the `else` region (yielding `false_val` == 2.0) is taken.
    assert_eq!(result, 2.0);
}

// `cf.if` without an `else` region and without results
#[test]
fn test_if_op_without_else_to_llvm_conversion() {
    init_env_logger_for_tests!();
    let ctx = &mut Context::new();

    let input_ir = r#"
        builtin.module @test_module {
          ^entry():
            llvm.func @test_if_no_else: llvm.func <builtin.fp32 () variadic = false> [] {
            ^entry():
                zero = builtin.constant <builtin.integer <0: i64>> : builtin.integer i64;
                one = builtin.constant <builtin.integer <1: i64>> : builtin.integer i64;
                cond = llvm.icmp zero <ULT> one : builtin.integer i1;
                unused = builtin.constant <builtin.single 9.0> : builtin.fp32;
                result = builtin.constant <builtin.single 42.0> : builtin.fp32;
                cf.if cond -> () {
                    ^entry():
                        cf.yield
                };
                llvm.return result
            }
        }
        "#;

    let state_stream = state_stream_from_iterator(
        input_ir.chars(),
        parsable::State::new(ctx, location::Source::InMemory),
    );
    let parsed = spaced(Operation::top_level_parser())
        .parse(state_stream)
        .map(|(op, _)| op)
        .map_err(|err| input_error_noloc!(err));

    let parsed_op = parsed.expect_ok(ctx);
    let module_op = Operation::get_op::<ModuleOp>(parsed_op, ctx).unwrap();
    verify_op(&module_op, ctx).expect_ok(ctx);

    // With no `else` region, control must also continue directly after the op.
    expect![[r#"
        cf.if: parent -> region 0: [], reads: []
        cf.if: parent -> after: [], reads: []
        cf.if: cf.yield  -> after: [], reads: []
        cf.if: region 0 successors: [], repetitive: false
    "#]]
    .assert_eq(&region_edges_summary(ctx, parsed_op));

    apply_dialect_conversion(ctx, &mut CFToLLVM, parsed_op).expect_ok(ctx);

    expect![[r#"
        builtin.module @test_module 
        {
          ^entry_block1v1() !0:
            llvm.func @test_if_no_else: llvm.func <builtin.fp32 () variadic = false>
              [] 
            {
              ^entry_block2v1() !1:
                zero_v5 = llvm.constant <builtin.integer <0: i64>> : builtin.integer i64 !2;
                one_v6 = llvm.constant <builtin.integer <1: i64>> : builtin.integer i64 !3;
                cond_v2 = llvm.icmp zero_v5 <ULT> one_v6 : builtin.integer i1 !4;
                unused_v7 = llvm.constant <builtin.single 9> : builtin.fp32  !5;
                result_v8 = llvm.constant <builtin.single 42> : builtin.fp32  !6;
                llvm.cond_br if cond_v2 ^entry_block3v1() else ^entry_split_block4v1()

              ^entry_block3v1() !7:
                llvm.br ^entry_split_block4v1()

              ^entry_split_block4v1():
                llvm.return result_v8 !8
            } !9
        }"#]]
    .assert_eq(&module_op.disp(ctx).to_string());
    verify_op(&module_op, ctx).expect_ok(ctx);

    let llvm_ctx = LLVMContext::default();
    let llvm_ir =
        pliron_llvm::to_llvm_ir::convert_module(ctx, &llvm_ctx, module_op, Default::default())
            .expect_ok(ctx);
    llvm_ir
        .verify()
        .inspect_err(|e| println!("LLVM-IR verification failed: {}", e))
        .unwrap();

    let jit = SimpleJIT::new(llvm_ctx, llvm_ir).expect("Failed to create JIT");
    let f = unsafe { jit.lookup_symbol::<fn() -> f32>("test_if_no_else") }
        .expect("Failed to lookup symbol");
    let result = f();
    assert_eq!(result, 42.0);
}

// `cf.if` with results must have an `else` region
#[test]
fn test_if_op_missing_else_with_results_rejected() {
    init_env_logger_for_tests!();
    let ctx = &mut Context::new();

    let input_ir = r#"
        builtin.module @test_module {
          ^entry():
            llvm.func @test_if: llvm.func <builtin.fp32 () variadic = false> [] {
            ^entry():
                zero = builtin.constant <builtin.integer <0: i64>> : builtin.integer i64;
                one = builtin.constant <builtin.integer <1: i64>> : builtin.integer i64;
                cond = llvm.icmp zero <ULT> one : builtin.integer i1;
                true_val = builtin.constant <builtin.single 1.0> : builtin.fp32;
                result = cf.if cond -> (builtin.fp32) {
                    ^entry():
                        cf.yield true_val
                };
                llvm.return result
            }
        }
        "#;

    let state_stream = state_stream_from_iterator(
        input_ir.chars(),
        parsable::State::new(ctx, location::Source::InMemory),
    );
    let parsed = spaced(Operation::top_level_parser())
        .parse(state_stream)
        .map(|(op, _)| op)
        .map_err(|err| input_error_noloc!(err));

    let parsed_op = parsed.expect_ok(ctx);
    let module_op = Operation::get_op::<ModuleOp>(parsed_op, ctx).unwrap();

    let err = verify_op(&module_op, ctx).unwrap_err();
    let err = err.err.downcast_ref::<IfOpVerifyErr>().unwrap();
    assert!(matches!(err, IfOpVerifyErr::MissingElseRegion));
}

// `cf.if`'s regions must be single-block
#[test]
fn test_if_op_execute_region_in_then_branch_to_llvm_conversion() {
    init_env_logger_for_tests!();
    let ctx = &mut Context::new();

    let input_ir = r#"
        builtin.module @test_module {
          ^entry():
            llvm.func @test_if_execute_region: llvm.func <builtin.fp32 () variadic = false> [] {
            ^entry():
                zero = builtin.constant <builtin.integer <0: i64>> : builtin.integer i64;
                one = builtin.constant <builtin.integer <1: i64>> : builtin.integer i64;
                cond = llvm.icmp zero <ULT> one : builtin.integer i1;
                inc = builtin.constant <builtin.single 3.5> : builtin.fp32;
                false_val = builtin.constant <builtin.single 2.0> : builtin.fp32;
                result = cf.if cond -> (builtin.fp32) {
                    ^entry():
                        v = cf.execute_region -> (builtin.fp32) {
                            ^entry():
                                cf.br ^next(inc)
                            ^next(w : builtin.fp32):
                                cf.yield w
                        };
                        cf.yield v
                } else {
                    ^entry():
                        cf.yield false_val
                };
                llvm.return result
            }
        }
        "#;

    let state_stream = state_stream_from_iterator(
        input_ir.chars(),
        parsable::State::new(ctx, location::Source::InMemory),
    );
    let parsed = spaced(Operation::top_level_parser())
        .parse(state_stream)
        .map(|(op, _)| op)
        .map_err(|err| input_error_noloc!(err));

    let parsed_op = parsed.expect_ok(ctx);
    let module_op = Operation::get_op::<ModuleOp>(parsed_op, ctx).unwrap();
    verify_op(&module_op, ctx).expect_ok(ctx);

    apply_dialect_conversion(ctx, &mut CFToLLVM, parsed_op).expect_ok(ctx);
    expect![[r#"
        builtin.module @test_module 
        {
          ^entry_block1v1() !0:
            llvm.func @test_if_execute_region: llvm.func <builtin.fp32 () variadic = false>
              [] 
            {
              ^entry_block2v1() !1:
                zero_v8 = llvm.constant <builtin.integer <0: i64>> : builtin.integer i64 !2;
                one_v9 = llvm.constant <builtin.integer <1: i64>> : builtin.integer i64 !3;
                cond_v2 = llvm.icmp zero_v8 <ULT> one_v9 : builtin.integer i1 !4;
                inc_v10 = llvm.constant <builtin.single 3.5> : builtin.fp32  !5;
                false_val_v11 = llvm.constant <builtin.single 2> : builtin.fp32  !6;
                llvm.cond_br if cond_v2 ^entry_block3v1() else ^entry_block5v3()

              ^entry_block3v1() !7:
                llvm.br ^entry_block4v1()

              ^entry_block4v1() !8:
                llvm.br ^next_block6v1(inc_v10) !9

              ^next_block6v1(w_v7: builtin.fp32 ) !10:
                llvm.br ^entry_split_block8v1(w_v7)

              ^entry_split_block8v1(v_v13: builtin.fp32 ) !11:
                llvm.br ^entry_split_block7v1(v_v13)

              ^entry_block5v3() !12:
                llvm.br ^entry_split_block7v1(false_val_v11)

              ^entry_split_block7v1(result_v12: builtin.fp32 ) !13:
                llvm.return result_v12 !14
            } !15
        }"#]]
    .assert_eq(&module_op.disp(ctx).to_string());
    verify_op(&module_op, ctx).expect_ok(ctx);

    let llvm_ctx = LLVMContext::default();
    let llvm_ir =
        pliron_llvm::to_llvm_ir::convert_module(ctx, &llvm_ctx, module_op, Default::default())
            .expect_ok(ctx);
    llvm_ir
        .verify()
        .inspect_err(|e| println!("LLVM-IR verification failed: {}", e))
        .unwrap();

    let jit = SimpleJIT::new(llvm_ctx, llvm_ir).expect("Failed to create JIT");
    let f = unsafe { jit.lookup_symbol::<fn() -> f32>("test_if_execute_region") }
        .expect("Failed to lookup symbol");
    let result = f();
    // 0 < 1 is true, so the `then` region is taken; its `cf.execute_region`
    // branches through a second block before yielding `inc` == 3.5.
    assert_eq!(result, 3.5);
}

// `cf.if`'s regions must each have a single block.
#[test]
fn test_if_op_multi_block_region_rejected() {
    init_env_logger_for_tests!();
    let ctx = &mut Context::new();

    let input_ir = r#"
        builtin.module @test_module {
          ^entry():
            llvm.func @test_if_multi_block: llvm.func <builtin.fp32 () variadic = false> [] {
                ^entry():
                    zero = builtin.constant <builtin.integer <0: i64>> : builtin.integer i64;
                    one = builtin.constant <builtin.integer <1: i64>> : builtin.integer i64;
                    cond = llvm.icmp zero <ULT> one : builtin.integer i1;
                    inc = builtin.constant <builtin.single 3.5> : builtin.fp32;
                    false_val = builtin.constant <builtin.single 2.0> : builtin.fp32;
                    result = cf.if cond -> (builtin.fp32) {
                        ^entry():
                            cf.br ^next(inc)
                        ^next(v : builtin.fp32):
                            cf.yield v
                    } else {
                        ^entry():
                            cf.yield false_val
                    };
                    llvm.return result
            }
        }
        "#;

    let state_stream = state_stream_from_iterator(
        input_ir.chars(),
        parsable::State::new(ctx, location::Source::InMemory),
    );
    let parsed = spaced(Operation::top_level_parser())
        .parse(state_stream)
        .map(|(op, _)| op)
        .map_err(|err| input_error_noloc!(err));

    let parsed_op = parsed.expect_ok(ctx);
    let module_op = Operation::get_op::<ModuleOp>(parsed_op, ctx).unwrap();

    let err = verify_op(&module_op, ctx).unwrap_err();
    err.err
        .downcast_ref::<SingleBlockRegionVerifyErr>()
        .unwrap();
}
