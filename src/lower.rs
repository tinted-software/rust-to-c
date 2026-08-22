//! Lowers a single function's rustc MIR body into an `rc`-dialect [`FuncOp`].
//!
//! Every MIR [`Local`] becomes an [`AllocaOp`] slot; every MIR [`BasicBlock`]
//! becomes one pliron `BasicBlock`. Every unsupported construct pushes one
//! [`Diagnostics`] entry and aborts only that function's lowering (the driver
//! moves on to the next queued function so a single run reports everything).

use crate::diagnostics::Diagnostics;
use crate::dialect::{
    AllocaOp, BinOp, BinOpKind, BranchOp, CallOp, CastOp, CondBranchOp, ConstOp, NegOp, NotOp,
    ReturnOp, SwitchOp, UnreachableOp,
};
use pliron::{
    basic_block::BasicBlock,
    builtin::{
        attributes::{IdentifierAttr, IntegerAttr},
        ops::FuncOp,
        types::{FunctionType, IntegerType, Signedness},
    },
    context::{Context, Ptr},
    irbuild::{
        inserter::{IRInserter, Inserter},
        listener::DummyListener,
    },
    r#type::TypeHandle,
    utils::apint::{APInt, bw},
    value::Value,
};
use rustc_public::mir::mono::Instance;
use rustc_public::mir::{
    BasicBlockIdx, BinOp as MirBinOp, Body, CastKind, ConstOperand, Local, Operand as MirOperand,
    Place, Rvalue, StatementKind, Terminator, TerminatorKind, UnOp as MirUnOp,
};
use rustc_public::ty::{ConstantKind, RigidTy, Ty, TyKind};
use std::collections::HashMap;

type OpInserter = IRInserter<DummyListener>;

/// Result of lowering one function: the produced op, plus every callee this
/// function directly invokes (for the driver's worklist).
pub struct Lowered {
    pub func_op: FuncOp,
    pub callees: Vec<Instance>,
}

pub fn lower_function(
    ctx: &mut Context,
    instance: Instance,
    diags: &mut Diagnostics,
) -> Option<Lowered> {
    let body = instance.body()?;
    let name: pliron::identifier::Identifier = instance
        .mangled_name()
        .as_str()
        .try_into()
        .expect("mangled names are valid identifiers");

    let mut arg_tys = Vec::with_capacity(body.arg_locals().len());
    for local in body.arg_locals() {
        arg_tys.push(ty_to_type_handle(ctx, local.ty, local.span, diags)?);
    }
    let is_void =
        matches!(body.ret_local().ty.kind(), TyKind::RigidTy(RigidTy::Tuple(fs)) if fs.is_empty());
    let ret_ty = if is_void {
        None
    } else {
        Some(ty_to_type_handle(
            ctx,
            body.ret_local().ty,
            body.ret_local().span,
            diags,
        )?)
    };
    let func_ty = FunctionType::get(ctx, arg_tys, ret_ty.into_iter().collect());
    let func_op = FuncOp::new(ctx, name, func_ty);

    let mut callees = Vec::new();
    let entry = func_op.get_entry_block(ctx);

    // Pre-create one pliron BasicBlock per MIR block so branch targets resolve forward.
    let region = pliron::builtin::op_interfaces::OneRegionInterface::get_region(&func_op, ctx);
    let mut blocks: Vec<Ptr<BasicBlock>> = Vec::with_capacity(body.blocks.len());
    for i in 0..body.blocks.len() {
        if i == 0 {
            blocks.push(entry);
        } else {
            let b = BasicBlock::new(ctx, None, vec![]);
            b.insert_at_back(region, ctx);
            blocks.push(b);
        }
    }

    // Locals prologue: alloca every local (except a void return slot, which
    // has no representable type) at the entry block's front, storing incoming
    // block arguments (function parameters) into their slots.
    let mut ins = OpInserter::new_at_block_start(entry);
    let mut slots: HashMap<Local, (Value, TypeHandle)> = HashMap::new();
    let mut unsupported = false;
    for (idx, decl) in body.local_decls() {
        if idx == 0 && is_void {
            continue;
        }
        if matches!(decl.ty.kind(), TyKind::RigidTy(RigidTy::Never)) {
            // Only ever the destination place of a diverging call, which this
            // milestone rejects outright (see the `Call` terminator arm); the
            // value is never actually produced or observed.
            continue;
        }
        let Some(ty) = ty_to_type_handle(ctx, decl.ty, decl.span, diags) else {
            unsupported = true;
            continue;
        };
        let alloca = AllocaOp::new(ctx, ty);
        let slot = pliron::builtin::op_interfaces::OneResultInterface::get_result(&alloca, ctx);
        ins.append_op(ctx, &alloca);
        slots.insert(idx, (slot, ty));
    }
    if unsupported {
        // At least one local had an unsupported type; diagnostics already pushed.
        return None;
    }
    for (arg_idx, local_idx) in (1..=body.arg_locals().len()).enumerate() {
        let (slot, _) = slots[&local_idx];
        let param_val = entry.deref(ctx).get_argument(arg_idx);
        let store = crate::dialect::StoreOp::new(ctx, slot, param_val);
        ins.append_op(ctx, &store);
    }

    let mut ok = true;
    for (bb_idx, bb) in body.blocks.iter().enumerate() {
        let block = blocks[bb_idx];
        let mut ins = if bb_idx == 0 {
            OpInserter::new_at_block_end(block)
        } else {
            OpInserter::new_at_block_end(block)
        };
        for stmt in &bb.statements {
            if !lower_statement(ctx, &mut ins, &slots, &body, stmt, diags) {
                ok = false;
            }
        }
        if !lower_terminator(
            ctx,
            &mut ins,
            &slots,
            &blocks,
            &body,
            &bb.terminator,
            &mut callees,
            diags,
        ) {
            ok = false;
        }
    }

    if !ok {
        return None;
    }
    Some(Lowered { func_op, callees })
}

fn ty_to_type_handle(
    ctx: &mut Context,
    ty: Ty,
    span: rustc_public::ty::Span,
    diags: &mut Diagnostics,
) -> Option<TypeHandle> {
    match ty.kind() {
        TyKind::RigidTy(RigidTy::Bool) => {
            Some(IntegerType::get(ctx, 1, Signedness::Signless).into())
        }
        TyKind::RigidTy(RigidTy::Int(int_ty)) => {
            Some(IntegerType::get(ctx, (int_ty.num_bytes() * 8) as u32, Signedness::Signed).into())
        }
        TyKind::RigidTy(RigidTy::Uint(uint_ty)) => Some(
            IntegerType::get(ctx, (uint_ty.num_bytes() * 8) as u32, Signedness::Unsigned).into(),
        ),
        other => {
            diags.push(
                span,
                format!("unsupported type `{other:?}` is not yet supported: only integers and bool are supported"),
            );
            None
        }
    }
}

fn lower_statement(
    ctx: &mut Context,
    ins: &mut OpInserter,
    slots: &HashMap<Local, (Value, TypeHandle)>,
    body: &Body,
    stmt: &rustc_public::mir::Statement,
    diags: &mut Diagnostics,
) -> bool {
    let span = stmt.source_info.span;
    match &stmt.kind {
        StatementKind::Nop
        | StatementKind::StorageLive(_)
        | StatementKind::StorageDead(_)
        | StatementKind::FakeRead(..)
        | StatementKind::PlaceMention(_)
        | StatementKind::AscribeUserType { .. }
        | StatementKind::Coverage(_)
        | StatementKind::ConstEvalCounter => true,
        StatementKind::Assign(place, rvalue) => {
            let Some((dest_slot, dest_ty)) = place_slot(place, slots, span, diags) else {
                return false;
            };
            let Some(value) = lower_rvalue(ctx, ins, slots, body, rvalue, dest_ty, span, diags)
            else {
                return false;
            };
            let store = crate::dialect::StoreOp::new(ctx, dest_slot, value);
            ins.append_op(ctx, &store);
            true
        }
        other => {
            diags.push(
                span,
                format!("unsupported statement `{other:?}` is not yet supported"),
            );
            false
        }
    }
}

fn place_slot(
    place: &Place,
    slots: &HashMap<Local, (Value, TypeHandle)>,
    span: rustc_public::ty::Span,
    diags: &mut Diagnostics,
) -> Option<(Value, TypeHandle)> {
    if !place.projection.is_empty() {
        diags.push(
            span,
            "projections (fields, derefs, indexing) are not yet supported",
        );
        return None;
    }
    slots.get(&place.local).copied()
}

fn lower_rvalue(
    ctx: &mut Context,
    ins: &mut OpInserter,
    slots: &HashMap<Local, (Value, TypeHandle)>,
    body: &Body,
    rvalue: &Rvalue,
    dest_ty: TypeHandle,
    span: rustc_public::ty::Span,
    diags: &mut Diagnostics,
) -> Option<Value> {
    match rvalue {
        Rvalue::Use(operand, _) => lower_operand(ctx, ins, slots, body, operand, span, diags),
        Rvalue::BinaryOp(op, lhs, rhs) => {
            let lhs_v = lower_operand(ctx, ins, slots, body, lhs, span, diags)?;
            let rhs_v = lower_operand(ctx, ins, slots, body, rhs, span, diags)?;
            let kind = binop_kind(*op, span, diags)?;
            let op = BinOp::new(ctx, kind, dest_ty, lhs_v, rhs_v);
            let result = pliron::builtin::op_interfaces::OneResultInterface::get_result(&op, ctx);
            ins.append_op(ctx, &op);
            Some(result)
        }
        Rvalue::CheckedBinaryOp(..) => {
            diags.push(
                span,
                "overflow-checked arithmetic requires tuple support (not yet implemented)",
            );
            None
        }
        Rvalue::UnaryOp(op, operand) => {
            let v = lower_operand(ctx, ins, slots, body, operand, span, diags)?;
            match op {
                MirUnOp::Not => {
                    let op = NotOp::new(ctx, dest_ty, v);
                    let result =
                        pliron::builtin::op_interfaces::OneResultInterface::get_result(&op, ctx);
                    ins.append_op(ctx, &op);
                    Some(result)
                }
                MirUnOp::Neg => {
                    let op = NegOp::new(ctx, dest_ty, v);
                    let result =
                        pliron::builtin::op_interfaces::OneResultInterface::get_result(&op, ctx);
                    ins.append_op(ctx, &op);
                    Some(result)
                }
                MirUnOp::PtrMetadata => {
                    diags.push(span, "`PtrMetadata` is not yet supported");
                    None
                }
            }
        }
        Rvalue::Cast(CastKind::IntToInt, operand, _ty) => {
            let v = lower_operand(ctx, ins, slots, body, operand, span, diags)?;
            let op = CastOp::new(ctx, dest_ty, v);
            let result = pliron::builtin::op_interfaces::OneResultInterface::get_result(&op, ctx);
            ins.append_op(ctx, &op);
            Some(result)
        }
        Rvalue::Cast(kind, ..) => {
            diags.push(
                span,
                format!("cast kind `{kind:?}` is not yet supported: only integer-to-integer casts are supported"),
            );
            None
        }
        other => {
            diags.push(
                span,
                format!("unsupported rvalue `{other:?}` is not yet supported"),
            );
            None
        }
    }
}

fn binop_kind(
    op: MirBinOp,
    span: rustc_public::ty::Span,
    diags: &mut Diagnostics,
) -> Option<BinOpKind> {
    Some(match op {
        MirBinOp::Add => BinOpKind::Add,
        MirBinOp::Sub => BinOpKind::Sub,
        MirBinOp::Mul => BinOpKind::Mul,
        MirBinOp::Div => BinOpKind::Div,
        MirBinOp::Rem => BinOpKind::Rem,
        MirBinOp::BitXor => BinOpKind::BitXor,
        MirBinOp::BitAnd => BinOpKind::BitAnd,
        MirBinOp::BitOr => BinOpKind::BitOr,
        MirBinOp::Shl => BinOpKind::Shl,
        MirBinOp::Shr => BinOpKind::Shr,
        MirBinOp::Eq => BinOpKind::Eq,
        MirBinOp::Lt => BinOpKind::Lt,
        MirBinOp::Le => BinOpKind::Le,
        MirBinOp::Ne => BinOpKind::Ne,
        MirBinOp::Ge => BinOpKind::Ge,
        MirBinOp::Gt => BinOpKind::Gt,
        other => {
            diags.push(
                span,
                format!("binary operator `{other:?}` is not yet supported"),
            );
            return None;
        }
    })
}

fn lower_operand(
    ctx: &mut Context,
    ins: &mut OpInserter,
    slots: &HashMap<Local, (Value, TypeHandle)>,
    body: &Body,
    operand: &MirOperand,
    span: rustc_public::ty::Span,
    diags: &mut Diagnostics,
) -> Option<Value> {
    match operand {
        MirOperand::Copy(place) | MirOperand::Move(place) => {
            let (slot, ty) = place_slot(place, slots, span, diags)?;
            let load = crate::dialect::LoadOp::new(ctx, slot, ty);
            let result = pliron::builtin::op_interfaces::OneResultInterface::get_result(&load, ctx);
            ins.append_op(ctx, &load);
            Some(result)
        }
        MirOperand::Constant(c) => lower_const(ctx, ins, body, c, span, diags),
        MirOperand::RuntimeChecks(_) => {
            diags.push(span, "`cfg!`-style runtime checks are not yet supported");
            None
        }
    }
}

fn lower_const(
    ctx: &mut Context,
    ins: &mut OpInserter,
    _body: &Body,
    c: &ConstOperand,
    span: rustc_public::ty::Span,
    diags: &mut Diagnostics,
) -> Option<Value> {
    let ty = c.ty();
    let signedness = match ty.kind() {
        TyKind::RigidTy(RigidTy::Bool) => Signedness::Signless,
        TyKind::RigidTy(RigidTy::Int(_)) => Signedness::Signed,
        TyKind::RigidTy(RigidTy::Uint(_)) => Signedness::Unsigned,
        other => {
            diags.push(
                span,
                format!(
                    "unsupported constant type `{other:?}` is not yet supported: only integers and bool are supported"
                ),
            );
            return None;
        }
    };
    let width = match ty.kind() {
        TyKind::RigidTy(RigidTy::Bool) => 1u32,
        TyKind::RigidTy(RigidTy::Int(t)) => (t.num_bytes() * 8) as u32,
        TyKind::RigidTy(RigidTy::Uint(t)) => (t.num_bytes() * 8) as u32,
        _ => unreachable!("checked above"),
    };
    let raw: u128 = match c.const_.kind() {
        ConstantKind::Allocated(alloc) => match alloc.read_uint() {
            Ok(v) => v,
            Err(_) => {
                diags.push(span, "constant value could not be read as an integer");
                return None;
            }
        },
        ConstantKind::Ty(_) => match c.const_.eval_target_usize() {
            Ok(v) => v as u128,
            Err(_) => {
                diags.push(
                    span,
                    "only target-usize-representable `const` generics are supported",
                );
                return None;
            }
        },
        ConstantKind::Unevaluated(_) => {
            diags.push(span, "unevaluated constants are not yet supported");
            return None;
        }
        ConstantKind::ZeroSized => 0u128,
        ConstantKind::Param(_) => {
            diags.push(span, "const generic parameters are not yet supported");
            return None;
        }
    };
    let int_ty = IntegerType::get(ctx, width, signedness);
    let attr = IntegerAttr::new(int_ty, APInt::from_u128(raw as u128, bw(width as usize)));
    let const_op = ConstOp::new(ctx, attr);
    let result = pliron::builtin::op_interfaces::OneResultInterface::get_result(&const_op, ctx);
    ins.append_op(ctx, &const_op);
    Some(result)
}

fn lower_terminator(
    ctx: &mut Context,
    ins: &mut OpInserter,
    slots: &HashMap<Local, (Value, TypeHandle)>,
    blocks: &[Ptr<BasicBlock>],
    body: &Body,
    term: &Terminator,
    callees: &mut Vec<Instance>,
    diags: &mut Diagnostics,
) -> bool {
    let span = term.source_info.span;
    match &term.kind {
        TerminatorKind::Goto { target } => {
            let br = BranchOp::new(ctx, blocks[*target]);
            ins.append_op(ctx, &br);
            true
        }
        TerminatorKind::Return => {
            match slots.get(&0usize) {
                Some(&(ret_slot, ret_ty)) => {
                    let load = crate::dialect::LoadOp::new(ctx, ret_slot, ret_ty);
                    let val =
                        pliron::builtin::op_interfaces::OneResultInterface::get_result(&load, ctx);
                    ins.append_op(ctx, &load);
                    let ret = ReturnOp::new(ctx, Some(val));
                    ins.append_op(ctx, &ret);
                }
                None => {
                    let ret = ReturnOp::new(ctx, None);
                    ins.append_op(ctx, &ret);
                }
            }
            true
        }
        TerminatorKind::Unreachable => {
            let op = UnreachableOp::new(ctx);
            ins.append_op(ctx, &op);
            true
        }
        TerminatorKind::SwitchInt { discr, targets } => {
            let Some(discr_v) = lower_operand(ctx, ins, slots, body, discr, span, diags) else {
                return false;
            };
            let branches: Vec<(u128, BasicBlockIdx)> = targets.branches().collect();
            if branches.len() == 1 && branches[0].0 == 0 {
                // `if` on a bool: branch 0 (false) is the else target, `otherwise` is the then target.
                let else_dest = blocks[branches[0].1];
                let then_dest = blocks[targets.otherwise()];
                let op = CondBranchOp::new(ctx, discr_v, then_dest, else_dest);
                ins.append_op(ctx, &op);
            } else {
                let discr_ty = discr.ty(body.locals()).ok();
                let width = discr_ty.and_then(|t| match t.kind() {
                    TyKind::RigidTy(RigidTy::Bool) => Some(1u32),
                    TyKind::RigidTy(RigidTy::Int(t)) => Some((t.num_bytes() * 8) as u32),
                    TyKind::RigidTy(RigidTy::Uint(t)) => Some((t.num_bytes() * 8) as u32),
                    _ => None,
                });
                let Some(width) = width else {
                    diags.push(span, "switch discriminant must be an integer or bool");
                    return false;
                };
                let int_ty = IntegerType::get(ctx, width, Signedness::Signless);
                let cases: Vec<IntegerAttr> = branches
                    .iter()
                    .map(|(v, _)| {
                        IntegerAttr::new(int_ty, APInt::from_u128(*v, bw(width as usize)))
                    })
                    .collect();
                let mut dests: Vec<Ptr<BasicBlock>> =
                    branches.iter().map(|(_, t)| blocks[*t]).collect();
                dests.push(blocks[targets.otherwise()]);
                let op = SwitchOp::new(ctx, discr_v, cases, dests);
                ins.append_op(ctx, &op);
            }
            true
        }
        TerminatorKind::Call {
            func,
            args,
            destination,
            target,
            unwind,
        } => {
            if matches!(unwind, rustc_public::mir::UnwindAction::Cleanup(_)) {
                diags.push(span, "panic-unwinding calls are not yet supported");
                return false;
            }
            if target.is_none() {
                diags.push(
                    span,
                    "diverging calls (e.g. `std::process::exit`) are not yet supported",
                );
                return false;
            }
            let Ok(func_ty) = func.ty(body.locals()) else {
                diags.push(span, "could not determine callee type");
                return false;
            };
            let TyKind::RigidTy(RigidTy::FnDef(def, gen_args)) = func_ty.kind() else {
                diags.push(span, "indirect/closure calls are not yet supported");
                return false;
            };
            let Ok(callee_instance) = Instance::resolve(def, &gen_args) else {
                diags.push(span, "could not resolve callee instance");
                return false;
            };
            let mut arg_vals = Vec::with_capacity(args.len());
            for a in args {
                let Some(v) = lower_operand(ctx, ins, slots, body, a, span, diags) else {
                    return false;
                };
                arg_vals.push(v);
            }
            let Some((dest_slot, dest_ty)) = place_slot(destination, slots, span, diags) else {
                return false;
            };
            let callee_attr = IdentifierAttr::new(
                callee_instance
                    .mangled_name()
                    .as_str()
                    .try_into()
                    .expect("mangled names are valid identifiers"),
            );
            let call = CallOp::new(ctx, callee_attr, arg_vals, dest_ty);
            let result = pliron::builtin::op_interfaces::OneResultInterface::get_result(&call, ctx);
            ins.append_op(ctx, &call);
            let store = crate::dialect::StoreOp::new(ctx, dest_slot, result);
            ins.append_op(ctx, &store);
            callees.push(callee_instance);

            match target {
                Some(t) => {
                    let br = BranchOp::new(ctx, blocks[*t]);
                    ins.append_op(ctx, &br);
                }
                None => {
                    let op = UnreachableOp::new(ctx);
                    ins.append_op(ctx, &op);
                }
            }
            true
        }
        TerminatorKind::Assert { .. } => {
            diags.push(
                span,
                "runtime assertions (bounds/overflow checks) are not yet supported",
            );
            false
        }
        other => {
            diags.push(
                span,
                format!("unsupported terminator `{other:?}` is not yet supported"),
            );
            false
        }
    }
}
