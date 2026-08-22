//! Lowers a single function's rustc MIR body into an `rc`-dialect [`FuncOp`].
//!
//! Every MIR [`Local`] becomes an [`AllocaOp`] slot; every MIR [`BasicBlock`]
//! becomes one pliron `BasicBlock`. Every unsupported construct pushes one
//! [`Diagnostics`] entry and aborts only that function's lowering (the driver
//! moves on to the next queued function so a single run reports everything).

use crate::asm;
use crate::diagnostics::Diagnostics;
use crate::dialect::{
    AggregateOp, AllocaOp, ArrayType, AsmOp, AssertOp, BinOp, BinOpKind, BranchOp, CallOp,
    CallVoidOp, CastOp, CheckedBinOp, CondBranchOp, ConstOp, ExtractOp, F128Type, FieldPtrOp,
    FloatConstOp, FnAddrOp, ICallOp, ICallVoidOp, IdxPtrOp, NegOp, NotOp, PtrType, ReturnOp,
    StrConstOp, StructType, SwitchOp, UnionType, UnreachableOp,
};
use pliron::{
    basic_block::BasicBlock,
    builtin::{
        attributes::{IdentifierAttr, IntegerAttr},
        ops::FuncOp,
        types::{FP16Type, FP32Type, FP64Type, FunctionType, IntegerType, Signedness},
    },
    context::{Context, Ptr},
    identifier::Identifier,
    irbuild::{
        inserter::{IRInserter, Inserter},
        listener::DummyListener,
    },
    r#type::{TypeHandle, Typed},
    utils::apint::{APInt, bw},
    value::Value,
};
use rustc_public::CrateDef;
use rustc_public::CrateDefType;
use rustc_public::mir::alloc::GlobalAlloc;
use rustc_public::mir::mono::{Instance, InstanceKind};
use rustc_public::mir::{
    BasicBlockIdx, BinOp as MirBinOp, Body, CastKind, ConstOperand, Local, Operand as MirOperand,
    Place, PointerCoercion, ProjectionElem, Rvalue, StatementKind, Terminator, TerminatorKind,
    UnOp as MirUnOp,
};
use rustc_public::target::{Endian, MachineInfo};
use rustc_public::ty::{AdtKind, ConstantKind, FloatTy, RigidTy, Ty, TyKind, VtblEntry};
use std::collections::HashMap;

type OpInserter = IRInserter<DummyListener>;

/// Result of lowering one function: the produced op, plus every callee this
/// function directly invokes (for the driver's worklist).
pub struct Lowered {
    pub func_op: FuncOp,
    pub callees: Vec<Instance>,
}

struct LoweredPlace {
    addr: Value,
    ty: TypeHandle,
    /// Length of an unsized slice place, if this address is the slice's data pointer.
    slice_len: Option<Value>,
}

pub fn lower_function(
    ctx: &mut Context,
    instance: Instance,
    diags: &mut Diagnostics,
) -> Option<Lowered> {
    if matches!(
        instance.kind,
        InstanceKind::Virtual { .. } | InstanceKind::LlvmIntrinsic
    ) {
        return None;
    }
    let body = instance.body()?;
    let name = ident(instance.mangled_name().as_str());

    let mut arg_tys = Vec::with_capacity(body.arg_locals().len());
    for local in body.arg_locals() {
        arg_tys.push(ty_to_type_handle(ctx, local.ty, local.span, diags)?);
    }
    let ret_kind = body.ret_local().ty.kind();
    let is_void = matches!(ret_kind, TyKind::RigidTy(RigidTy::Never))
        || matches!(ret_kind, TyKind::RigidTy(RigidTy::Tuple(fs)) if fs.is_empty());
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
            continue;
        }
        if matches!(decl.ty.kind(), TyKind::RigidTy(RigidTy::Tuple(fs)) if fs.is_empty()) {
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
        return None;
    }
    for (arg_idx, local_idx) in (1..=body.arg_locals().len()).enumerate() {
        let Some(&(slot, _)) = slots.get(&local_idx) else {
            continue;
        };
        let param_val = entry.deref(ctx).get_argument(arg_idx);
        let store = crate::dialect::StoreOp::new(ctx, slot, param_val);
        ins.append_op(ctx, &store);
    }

    let mut ok = true;
    for (bb_idx, bb) in body.blocks.iter().enumerate() {
        let block = blocks[bb_idx];
        let mut ins = OpInserter::new_at_block_end(block);
        for stmt in &bb.statements {
            if !lower_statement(ctx, &mut ins, &slots, &body, stmt, &mut callees, diags) {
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

fn pointer_bits() -> u32 {
    MachineInfo::target_pointer_width().bits() as u32
}

fn usize_ty(ctx: &Context) -> TypeHandle {
    IntegerType::get(ctx, pointer_bits(), Signedness::Unsigned).into()
}

fn as_struct(ctx: &Context, ty: TypeHandle) -> Option<StructType> {
    ty.deref(ctx).downcast_ref::<StructType>().cloned()
}

fn as_array(ctx: &Context, ty: TypeHandle) -> Option<ArrayType> {
    ty.deref(ctx).downcast_ref::<ArrayType>().cloned()
}

fn as_ptr_elem(ctx: &Context, ty: TypeHandle) -> Option<TypeHandle> {
    ty.deref(ctx)
        .downcast_ref::<PtrType>()
        .map(|p| p.elem_type())
}

fn as_union(ctx: &Context, ty: TypeHandle) -> Option<UnionType> {
    ty.deref(ctx).downcast_ref::<UnionType>().cloned()
}

fn is_tagged_enum(ctx: &Context, ty: TypeHandle) -> bool {
    let Some(s) = as_struct(ctx, ty) else {
        return false;
    };
    s.field_name(0).map(|n| n.to_string()) == Some("tag".into())
        && s.field_name(1).map(|n| n.to_string()) == Some("data".into())
        && s.field_ty(1).is_some_and(|d| as_union(ctx, d).is_some())
}

fn enum_to_type_handle(
    ctx: &mut Context,
    def: rustc_public::ty::AdtDef,
    args: rustc_public::ty::GenericArgs,
    span: rustc_public::ty::Span,
    diags: &mut Diagnostics,
) -> Option<TypeHandle> {
    let fieldless = def.variants().iter().all(|v| v.fields().is_empty());
    let discr_ty = ty_to_type_handle(
        ctx,
        RigidTy::Adt(def, args.clone()).discriminant_ty(),
        span,
        diags,
    )?;
    if fieldless {
        return Some(discr_ty);
    }
    let mut payloads = Vec::new();
    for (i, variant) in def.variants().into_iter().enumerate() {
        let rust_fields = variant.fields();
        let mut field_tys = Vec::new();
        let mut field_names = Vec::new();
        for (j, f) in rust_fields.iter().enumerate() {
            field_tys.push(ty_to_type_handle(ctx, f.ty_with_args(&args), span, diags)?);
            let n = f.name.clone();
            field_names.push(if n.is_empty() {
                ident(&format!("_{j}"))
            } else {
                ident(&n)
            });
        }
        let payload = if field_tys.is_empty() {
            unit_ty(ctx)?
        } else {
            let mut tag = format!("rc_ev_{}_{i}", def.trimmed_name());
            for f in &field_tys {
                tag.push('_');
                tag.push_str(&ty_c_tag(ctx, *f));
            }
            let fields: Vec<(Identifier, TypeHandle)> =
                field_names.into_iter().zip(field_tys).collect();
            StructType::get(ctx, ident(&tag), fields).into()
        };
        payloads.push((ident(&format!("v{i}")), payload));
    }
    let mut uname = format!("rc_eu_{}", def.trimmed_name());
    for (_, p) in &payloads {
        uname.push('_');
        uname.push_str(&ty_c_tag(ctx, *p));
    }
    let union_ty: TypeHandle = UnionType::get(ctx, ident(&uname), payloads).into();
    let mut sname = format!("rc_e_{}", def.trimmed_name());
    sname.push('_');
    sname.push_str(&ty_c_tag(ctx, discr_ty));
    sname.push('_');
    sname.push_str(&ty_c_tag(ctx, union_ty));
    Some(
        StructType::get(
            ctx,
            ident(&sname),
            vec![(ident("tag"), discr_ty), (ident("data"), union_ty)],
        )
        .into(),
    )
}

fn ident(s: &str) -> Identifier {
    let mut out = String::new();
    for c in s.chars() {
        if c.is_ascii_alphanumeric() || c == '_' {
            out.push(c);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() || out.as_bytes()[0].is_ascii_digit() {
        out = format!("rc_{out}");
    }
    out.try_into()
        .unwrap_or_else(|_| "rc_ty".try_into().expect("fallback identifier is valid"))
}

fn ty_c_tag(ctx: &Context, ty: TypeHandle) -> String {
    let t = ty.deref(ctx);
    if let Some(int_ty) = t.downcast_ref::<IntegerType>() {
        if int_ty.width() == 1 {
            return "bool".into();
        }
        let prefix = match int_ty.signedness() {
            Signedness::Unsigned => "uint",
            _ => "int",
        };
        return format!("{prefix}{}_t", int_ty.width());
    }
    if let Some(p) = t.downcast_ref::<PtrType>() {
        return format!("ptr_{}", ty_c_tag(ctx, p.elem_type()));
    }
    if let Some(s) = t.downcast_ref::<StructType>() {
        return s.name().to_string();
    }
    if let Some(u) = t.downcast_ref::<UnionType>() {
        return u.name().to_string();
    }
    if let Some(a) = t.downcast_ref::<ArrayType>() {
        return format!("arr_{}_{}", ty_c_tag(ctx, a.elem_type()), a.len());
    }
    if t.downcast_ref::<FP16Type>().is_some() {
        return "f16".into();
    }
    if t.downcast_ref::<FP32Type>().is_some() {
        return "float".into();
    }
    if t.downcast_ref::<FP64Type>().is_some() {
        return "double".into();
    }
    if t.downcast_ref::<F128Type>().is_some() {
        return "f128".into();
    }
    "ty".into()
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
        TyKind::RigidTy(RigidTy::Char) => {
            Some(IntegerType::get(ctx, 32, Signedness::Unsigned).into())
        }
        TyKind::RigidTy(RigidTy::Never) => unit_ty(ctx),
        TyKind::RigidTy(RigidTy::Float(FloatTy::F16)) => Some(FP16Type::get(ctx).into()),
        TyKind::RigidTy(RigidTy::Float(FloatTy::F32)) => Some(FP32Type::get(ctx).into()),
        TyKind::RigidTy(RigidTy::Float(FloatTy::F64)) => Some(FP64Type::get(ctx).into()),
        TyKind::RigidTy(RigidTy::Float(FloatTy::F128)) => Some(F128Type::get(ctx).into()),
        TyKind::RigidTy(RigidTy::Tuple(fields)) if fields.is_empty() => unit_ty(ctx),
        TyKind::RigidTy(RigidTy::Tuple(fields)) => {
            let mut field_tys = Vec::with_capacity(fields.len());
            for f in &fields {
                field_tys.push(ty_to_type_handle(ctx, *f, span, diags)?);
            }
            let mut tag = String::from("rc_tup");
            for f in &field_tys {
                tag.push('_');
                tag.push_str(&ty_c_tag(ctx, *f));
            }
            let name = ident(&tag);
            let fields: Vec<(Identifier, TypeHandle)> = field_tys
                .into_iter()
                .enumerate()
                .map(|(i, ty)| (ident(&format!("_{i}")), ty))
                .collect();
            Some(StructType::get(ctx, name, fields).into())
        }
        TyKind::RigidTy(RigidTy::Adt(def, args)) => match def.kind() {
            AdtKind::Struct => {
                let variant = def.variants().into_iter().next()?;
                let rust_fields = variant.fields();
                let mut field_tys = Vec::with_capacity(rust_fields.len());
                let mut field_names = Vec::with_capacity(rust_fields.len());
                for (i, f) in rust_fields.iter().enumerate() {
                    field_tys.push(ty_to_type_handle(ctx, f.ty_with_args(&args), span, diags)?);
                    let n = f.name.clone();
                    field_names.push(if n.is_empty() {
                        ident(&format!("_{i}"))
                    } else {
                        ident(&n)
                    });
                }
                let mut tag = format!("rc_s_{}", def.trimmed_name());
                for f in &field_tys {
                    tag.push('_');
                    tag.push_str(&ty_c_tag(ctx, *f));
                }
                let name = ident(&tag);
                let fields: Vec<(Identifier, TypeHandle)> =
                    field_names.into_iter().zip(field_tys).collect();
                Some(StructType::get(ctx, name, fields).into())
            }
            AdtKind::Enum => enum_to_type_handle(ctx, def, args, span, diags),
            AdtKind::Union => {
                let variant = def.variants().into_iter().next()?;
                let rust_fields = variant.fields();
                let mut field_tys = Vec::with_capacity(rust_fields.len());
                let mut field_names = Vec::with_capacity(rust_fields.len());
                for (i, f) in rust_fields.iter().enumerate() {
                    field_tys.push(ty_to_type_handle(ctx, f.ty_with_args(&args), span, diags)?);
                    let n = f.name.clone();
                    field_names.push(if n.is_empty() {
                        ident(&format!("_{i}"))
                    } else {
                        ident(&n)
                    });
                }
                let mut tag = format!("rc_u_{}", def.trimmed_name());
                for f in &field_tys {
                    tag.push('_');
                    tag.push_str(&ty_c_tag(ctx, *f));
                }
                let name = ident(&tag);
                let fields: Vec<(Identifier, TypeHandle)> =
                    field_names.into_iter().zip(field_tys).collect();
                Some(UnionType::get(ctx, name, fields).into())
            }
        },
        TyKind::RigidTy(RigidTy::Array(elem, len)) => {
            let elem_ty = ty_to_type_handle(ctx, elem, span, diags)?;
            let n = match len.eval_target_usize() {
                Ok(n) => n,
                Err(_) => {
                    diags.push(span, "array length could not be evaluated");
                    return None;
                }
            };
            Some(ArrayType::get(ctx, elem_ty, n).into())
        }
        TyKind::RigidTy(RigidTy::Pat(inner, _)) => ty_to_type_handle(ctx, inner, span, diags),
        TyKind::RigidTy(RigidTy::Slice(elem)) => slice_struct(ctx, elem, span, diags),
        TyKind::RigidTy(RigidTy::Ref(_, inner, _)) | TyKind::RigidTy(RigidTy::RawPtr(inner, _)) => {
            match inner.kind() {
                TyKind::RigidTy(RigidTy::Str) => {
                    let elem_ty: TypeHandle = IntegerType::get(ctx, 8, Signedness::Unsigned).into();
                    fat_slice_ty(ctx, elem_ty)
                }
                TyKind::RigidTy(RigidTy::Slice(elem)) => {
                    let elem_ty = ty_to_type_handle(ctx, elem, span, diags)?;
                    fat_slice_ty(ctx, elem_ty)
                }
                TyKind::RigidTy(RigidTy::Dynamic(..)) => fat_dyn_ty(ctx),
                _ => {
                    let inner_ty = ty_to_type_handle(ctx, inner, span, diags)?;
                    Some(PtrType::get(ctx, inner_ty).into())
                }
            }
        }
        TyKind::RigidTy(RigidTy::FnPtr(_)) | TyKind::RigidTy(RigidTy::FnDef(_, _)) => {
            let elem: TypeHandle = IntegerType::get(ctx, 8, Signedness::Unsigned).into();
            Some(PtrType::get(ctx, elem).into())
        }
        other => {
            diags.push(
                span,
                format!("unsupported type `{other:?}` is not yet supported"),
            );
            None
        }
    }
}

fn variant_to_usize(idx: rustc_public::ty::VariantIdx) -> usize {
    // `IndexedVal` lives on `rustc_public_bridge` and is only `pub(crate)` in
    // `rustc_public` today. Switch to the rustc_public re-export once it exists.
    rustc_public_bridge::IndexedVal::to_index(&idx)
}

fn unit_ty(ctx: &mut Context) -> Option<TypeHandle> {
    Some(StructType::get(ctx, ident("rc_unit"), vec![]).into())
}

fn fat_slice_ty(ctx: &Context, elem_ty: TypeHandle) -> Option<TypeHandle> {
    let ptr_ty: TypeHandle = PtrType::get(ctx, elem_ty).into();
    let len_ty = usize_ty(ctx);
    let name = ident(&format!("rc_slice_{}", ty_c_tag(ctx, elem_ty)));
    Some(
        StructType::get(
            ctx,
            name,
            vec![(ident("ptr"), ptr_ty), (ident("len"), len_ty)],
        )
        .into(),
    )
}

fn fat_dyn_ty(ctx: &Context) -> Option<TypeHandle> {
    let byte: TypeHandle = IntegerType::get(ctx, 8, Signedness::Unsigned).into();
    let ptr_ty: TypeHandle = PtrType::get(ctx, byte).into();
    Some(
        StructType::get(
            ctx,
            ident("rc_dyn"),
            vec![(ident("ptr"), ptr_ty), (ident("vtable"), ptr_ty)],
        )
        .into(),
    )
}

fn slice_struct(
    ctx: &mut Context,
    elem: Ty,
    span: rustc_public::ty::Span,
    diags: &mut Diagnostics,
) -> Option<TypeHandle> {
    let elem_ty = ty_to_type_handle(ctx, elem, span, diags)?;
    fat_slice_ty(ctx, elem_ty)
}

fn is_fat_slice_ty(ctx: &Context, ty: TypeHandle) -> bool {
    let Some(s) = as_struct(ctx, ty) else {
        return false;
    };
    if s.field_name(1).is_none() || s.field_name(0).is_none() {
        return false;
    }
    as_ptr_elem(ctx, s.field_ty(0).unwrap()).is_some()
        && s.field_name(0).map(|n| n.to_string()) == Some("ptr".into())
        && s.field_name(1).map(|n| n.to_string()) == Some("len".into())
}

fn is_fat_ptr_ty(ctx: &Context, ty: TypeHandle) -> bool {
    let Some(s) = as_struct(ctx, ty) else {
        return false;
    };
    let Some(f0) = s.field_ty(0) else {
        return false;
    };
    as_ptr_elem(ctx, f0).is_some()
        && s.field_name(0).map(|n| n.to_string()) == Some("ptr".into())
        && s.field_ty(1).is_some()
}

fn is_fat_dyn_ty(ctx: &Context, ty: TypeHandle) -> bool {
    let Some(s) = as_struct(ctx, ty) else {
        return false;
    };
    s.field_name(0).map(|n| n.to_string()) == Some("ptr".into())
        && s.field_name(1).map(|n| n.to_string()) == Some("vtable".into())
}

fn lower_statement(
    ctx: &mut Context,
    ins: &mut OpInserter,
    slots: &HashMap<Local, (Value, TypeHandle)>,
    body: &Body,
    stmt: &rustc_public::mir::Statement,
    callees: &mut Vec<Instance>,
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
        | StatementKind::ConstEvalCounter
        | StatementKind::Intrinsic(rustc_public::mir::NonDivergingIntrinsic::Assume(_)) => true,
        StatementKind::Assign(place, rvalue) => {
            if matches!(
                place.ty(body.locals()).ok().map(|t| t.kind()),
                Some(TyKind::RigidTy(RigidTy::Tuple(fs))) if fs.is_empty()
            ) {
                // Assigning `()`: evaluate rvalue only if it has side effects (calls
                // are terminators), so a unit rvalue can be ignored.
                return true;
            }
            let Some(dest) = lower_place(ctx, ins, slots, body, place, span, diags) else {
                return false;
            };
            let Some(value) =
                lower_rvalue(ctx, ins, slots, body, rvalue, dest.ty, span, callees, diags)
            else {
                return false;
            };
            let store = crate::dialect::StoreOp::new(ctx, dest.addr, value);
            ins.append_op(ctx, &store);
            true
        }
        StatementKind::SetDiscriminant {
            place,
            variant_index,
        } => {
            let Some(dest) = lower_place(ctx, ins, slots, body, place, span, diags) else {
                return false;
            };
            let Some(TyKind::RigidTy(RigidTy::Adt(def, _))) =
                place.ty(body.locals()).ok().map(|t| t.kind())
            else {
                diags.push(span, "set_discriminant on a non-ADT place");
                return false;
            };
            let discr = def.discriminant_for_variant(*variant_index);
            if is_tagged_enum(ctx, dest.ty) {
                let tag_ty = as_struct(ctx, dest.ty).and_then(|s| s.field_ty(0)).unwrap();
                let tag_ptr = emit_fieldptr(ctx, ins, dest.addr, 0, tag_ty);
                let Some(v) = emit_int_const(ctx, ins, tag_ty, discr.val) else {
                    return false;
                };
                let store = crate::dialect::StoreOp::new(ctx, tag_ptr, v);
                ins.append_op(ctx, &store);
            } else {
                let Some(v) = emit_int_const(ctx, ins, dest.ty, discr.val) else {
                    return false;
                };
                let store = crate::dialect::StoreOp::new(ctx, dest.addr, v);
                ins.append_op(ctx, &store);
            }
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

fn lower_place(
    ctx: &mut Context,
    ins: &mut OpInserter,
    slots: &HashMap<Local, (Value, TypeHandle)>,
    body: &Body,
    place: &Place,
    span: rustc_public::ty::Span,
    diags: &mut Diagnostics,
) -> Option<LoweredPlace> {
    let (mut addr, mut ty) = slots.get(&place.local).copied()?;
    let mut slice_len = None;
    let mut enum_variant = None;
    let mut place_ty = body.local_decl(place.local)?.ty;

    for proj in &place.projection {
        match proj {
            ProjectionElem::Deref => {
                if is_fat_slice_ty(ctx, ty) {
                    let s = as_struct(ctx, ty)?;
                    let ptr_ty = s.field_ty(0)?;
                    let len_field_ty = s.field_ty(1)?;
                    let data_ty = as_ptr_elem(ctx, ptr_ty)?;
                    let ptr_field = FieldPtrOp::new(ctx, addr, 0, PtrType::get(ctx, ptr_ty).into());
                    let ptr_field_v =
                        pliron::builtin::op_interfaces::OneResultInterface::get_result(
                            &ptr_field, ctx,
                        );
                    ins.append_op(ctx, &ptr_field);
                    let len_field =
                        FieldPtrOp::new(ctx, addr, 1, PtrType::get(ctx, len_field_ty).into());
                    let len_field_v =
                        pliron::builtin::op_interfaces::OneResultInterface::get_result(
                            &len_field, ctx,
                        );
                    ins.append_op(ctx, &len_field);
                    let load_ptr = crate::dialect::LoadOp::new(ctx, ptr_field_v, ptr_ty);
                    addr = pliron::builtin::op_interfaces::OneResultInterface::get_result(
                        &load_ptr, ctx,
                    );
                    ins.append_op(ctx, &load_ptr);
                    let load_len = crate::dialect::LoadOp::new(ctx, len_field_v, len_field_ty);
                    let len_v = pliron::builtin::op_interfaces::OneResultInterface::get_result(
                        &load_len, ctx,
                    );
                    ins.append_op(ctx, &load_len);
                    slice_len = Some(len_v);
                    ty = data_ty;
                } else if let Some(pointee) = as_ptr_elem(ctx, ty) {
                    let load = crate::dialect::LoadOp::new(ctx, addr, ty);
                    addr =
                        pliron::builtin::op_interfaces::OneResultInterface::get_result(&load, ctx);
                    ins.append_op(ctx, &load);
                    ty = pointee;
                    slice_len = None;
                } else {
                    diags.push(span, "deref of a non-pointer place is not yet supported");
                    return None;
                }
                place_ty = proj.ty(place_ty).ok()?;
            }
            ProjectionElem::Field(idx, field_ty) => {
                let fty = ty_to_type_handle(ctx, *field_ty, span, diags)?;
                if let Some(v) = enum_variant {
                    let s = as_struct(ctx, ty)?;
                    let data_ty = s.field_ty(1)?;
                    let data_ptr = emit_fieldptr(ctx, ins, addr, 1, data_ty);
                    let payload_ty = as_union(ctx, data_ty)?.field_ty(v)?;
                    let payload_ptr = emit_fieldptr(ctx, ins, data_ptr, v as u32, payload_ty);
                    addr = emit_fieldptr(ctx, ins, payload_ptr, *idx as u32, fty);
                    enum_variant = None;
                } else {
                    addr = emit_fieldptr(ctx, ins, addr, *idx as u32, fty);
                }
                ty = fty;
                slice_len = None;
                place_ty = *field_ty;
            }
            ProjectionElem::Index(local) => {
                let (idx_slot, idx_ty) = slots.get(local).copied()?;
                let load = crate::dialect::LoadOp::new(ctx, idx_slot, idx_ty);
                let index =
                    pliron::builtin::op_interfaces::OneResultInterface::get_result(&load, ctx);
                ins.append_op(ctx, &load);
                let elem_ty = as_array(ctx, ty).map(|a| a.elem_type()).unwrap_or(ty);
                let result_ptr: TypeHandle = PtrType::get(ctx, elem_ty).into();
                let op = IdxPtrOp::new(ctx, addr, index, result_ptr);
                addr = pliron::builtin::op_interfaces::OneResultInterface::get_result(&op, ctx);
                ins.append_op(ctx, &op);
                ty = elem_ty;
                slice_len = None;
                place_ty = proj.ty(place_ty).ok()?;
            }
            ProjectionElem::ConstantIndex {
                offset,
                from_end,
                min_length: _,
            } => {
                let elem_ty = as_array(ctx, ty).map(|a| a.elem_type()).unwrap_or(ty);
                let mut off = *offset;
                if *from_end {
                    if let Some(a) = as_array(ctx, ty) {
                        off = a.len().saturating_sub(*offset);
                    } else if let Some(len) = slice_len {
                        let c = emit_usize_const(ctx, ins, *offset);
                        let usize_t = usize_ty(ctx);
                        let sub = BinOp::new(ctx, BinOpKind::Sub, usize_t, len, c);
                        let index = pliron::builtin::op_interfaces::OneResultInterface::get_result(
                            &sub, ctx,
                        );
                        ins.append_op(ctx, &sub);
                        let result_ptr: TypeHandle = PtrType::get(ctx, elem_ty).into();
                        let op = IdxPtrOp::new(ctx, addr, index, result_ptr);
                        addr = pliron::builtin::op_interfaces::OneResultInterface::get_result(
                            &op, ctx,
                        );
                        ins.append_op(ctx, &op);
                        ty = elem_ty;
                        slice_len = None;
                        place_ty = proj.ty(place_ty).ok()?;
                        continue;
                    } else {
                        diags.push(span, "from-end constant index requires an array or slice");
                        return None;
                    }
                }
                let index = emit_usize_const(ctx, ins, off);
                let result_ptr: TypeHandle = PtrType::get(ctx, elem_ty).into();
                let op = IdxPtrOp::new(ctx, addr, index, result_ptr);
                addr = pliron::builtin::op_interfaces::OneResultInterface::get_result(&op, ctx);
                ins.append_op(ctx, &op);
                ty = elem_ty;
                slice_len = None;
                place_ty = proj.ty(place_ty).ok()?;
            }
            ProjectionElem::Downcast(vidx) => {
                enum_variant = Some(variant_to_usize(*vidx));
                place_ty = proj.ty(place_ty).ok()?;
            }
            ProjectionElem::Subslice { from, to, from_end } => {
                let elem_ty = as_array(ctx, ty).map(|a| a.elem_type()).unwrap_or(ty);
                let start = emit_usize_const(ctx, ins, *from);
                let result_ptr: TypeHandle = PtrType::get(ctx, elem_ty).into();
                let op = IdxPtrOp::new(ctx, addr, start, result_ptr);
                addr = pliron::builtin::op_interfaces::OneResultInterface::get_result(&op, ctx);
                ins.append_op(ctx, &op);
                let usize_t = usize_ty(ctx);
                let new_len = if *from_end {
                    let Some(len) = slice_len else {
                        diags.push(span, "from-end subslice requires a slice length");
                        return None;
                    };
                    let from_c = emit_usize_const(ctx, ins, *from);
                    let to_c = emit_usize_const(ctx, ins, *to);
                    let tmp = BinOp::new(ctx, BinOpKind::Sub, usize_t, len, from_c);
                    let tmp_v =
                        pliron::builtin::op_interfaces::OneResultInterface::get_result(&tmp, ctx);
                    ins.append_op(ctx, &tmp);
                    let sub = BinOp::new(ctx, BinOpKind::Sub, usize_t, tmp_v, to_c);
                    let v =
                        pliron::builtin::op_interfaces::OneResultInterface::get_result(&sub, ctx);
                    ins.append_op(ctx, &sub);
                    v
                } else {
                    emit_usize_const(ctx, ins, to.saturating_sub(*from))
                };
                slice_len = Some(new_len);
                ty = elem_ty;
                place_ty = proj.ty(place_ty).ok()?;
            }
            other => {
                diags.push(
                    span,
                    format!("place projection `{other:?}` is not yet supported"),
                );
                return None;
            }
        }
    }
    Some(LoweredPlace {
        addr,
        ty,
        slice_len,
    })
}

fn emit_usize_const(ctx: &mut Context, ins: &mut OpInserter, v: u64) -> Value {
    let width = pointer_bits();
    let int_ty = IntegerType::get(ctx, width, Signedness::Unsigned);
    let attr = IntegerAttr::new(int_ty, APInt::from_u128(v as u128, bw(width as usize)));
    let const_op = ConstOp::new(ctx, attr);
    let result = pliron::builtin::op_interfaces::OneResultInterface::get_result(&const_op, ctx);
    ins.append_op(ctx, &const_op);
    result
}

fn emit_fieldptr(
    ctx: &mut Context,
    ins: &mut OpInserter,
    base: Value,
    idx: u32,
    elem_ty: TypeHandle,
) -> Value {
    let op = FieldPtrOp::new(ctx, base, idx, PtrType::get(ctx, elem_ty).into());
    let v = pliron::builtin::op_interfaces::OneResultInterface::get_result(&op, ctx);
    ins.append_op(ctx, &op);
    v
}

fn emit_int_const(
    ctx: &mut Context,
    ins: &mut OpInserter,
    dest_ty: TypeHandle,
    raw: u128,
) -> Option<Value> {
    let (width, signedness) = {
        let borrowed = dest_ty.deref(ctx);
        let int_ty = borrowed.downcast_ref::<IntegerType>()?;
        (int_ty.width(), int_ty.signedness())
    };
    let int_ty = IntegerType::get(ctx, width, signedness);
    let attr = IntegerAttr::new(int_ty, APInt::from_u128(raw, bw(width as usize)));
    let const_op = ConstOp::new(ctx, attr);
    let result = pliron::builtin::op_interfaces::OneResultInterface::get_result(&const_op, ctx);
    ins.append_op(ctx, &const_op);
    Some(result)
}

fn emit_bool_const(ctx: &mut Context, ins: &mut OpInserter, v: bool) -> Value {
    let int_ty = IntegerType::get(ctx, 1, Signedness::Signless);
    let attr = IntegerAttr::new(int_ty, APInt::from_u128(v as u128, bw(1)));
    let const_op = ConstOp::new(ctx, attr);
    let result = pliron::builtin::op_interfaces::OneResultInterface::get_result(&const_op, ctx);
    ins.append_op(ctx, &const_op);
    result
}

fn lower_rvalue(
    ctx: &mut Context,
    ins: &mut OpInserter,
    slots: &HashMap<Local, (Value, TypeHandle)>,
    body: &Body,
    rvalue: &Rvalue,
    dest_ty: TypeHandle,
    span: rustc_public::ty::Span,
    callees: &mut Vec<Instance>,
    diags: &mut Diagnostics,
) -> Option<Value> {
    match rvalue {
        Rvalue::Use(operand, _) => {
            lower_operand(ctx, ins, slots, body, operand, span, callees, diags)
        }
        Rvalue::CopyForDeref(place) => {
            let p = lower_place(ctx, ins, slots, body, place, span, diags)?;
            let load = crate::dialect::LoadOp::new(ctx, p.addr, p.ty);
            let result = pliron::builtin::op_interfaces::OneResultInterface::get_result(&load, ctx);
            ins.append_op(ctx, &load);
            Some(result)
        }
        Rvalue::Ref(_, _, place) | Rvalue::AddressOf(_, place) => {
            lower_ref(ctx, ins, slots, body, place, dest_ty, span, diags)
        }
        Rvalue::Len(place) => {
            let p = lower_place(ctx, ins, slots, body, place, span, diags)?;
            if let Some(len) = p.slice_len {
                return Some(len);
            }
            if let Some(a) = as_array(ctx, p.ty) {
                return Some(emit_usize_const(ctx, ins, a.len()));
            }
            diags.push(
                span,
                "`Len` of a non-array/slice place is not yet supported",
            );
            None
        }
        Rvalue::BinaryOp(op, lhs, rhs) => {
            let lhs_v = lower_operand(ctx, ins, slots, body, lhs, span, callees, diags)?;
            let rhs_v = lower_operand(ctx, ins, slots, body, rhs, span, callees, diags)?;
            if matches!(op, MirBinOp::Cmp) {
                return emit_cmp(ctx, ins, dest_ty, lhs_v, rhs_v);
            }
            if matches!(op, MirBinOp::Offset) {
                let op = IdxPtrOp::new(ctx, lhs_v, rhs_v, dest_ty);
                let result =
                    pliron::builtin::op_interfaces::OneResultInterface::get_result(&op, ctx);
                ins.append_op(ctx, &op);
                return Some(result);
            }
            let kind = binop_kind(*op, span, diags)?;
            let op = BinOp::new(ctx, kind, dest_ty, lhs_v, rhs_v);
            let result = pliron::builtin::op_interfaces::OneResultInterface::get_result(&op, ctx);
            ins.append_op(ctx, &op);
            Some(result)
        }
        Rvalue::CheckedBinaryOp(op, lhs, rhs) => {
            let lhs_v = lower_operand(ctx, ins, slots, body, lhs, span, callees, diags)?;
            let rhs_v = lower_operand(ctx, ins, slots, body, rhs, span, callees, diags)?;
            let kind = binop_kind(*op, span, diags)?;
            let op = CheckedBinOp::new(ctx, kind, dest_ty, lhs_v, rhs_v);
            let result = pliron::builtin::op_interfaces::OneResultInterface::get_result(&op, ctx);
            ins.append_op(ctx, &op);
            Some(result)
        }
        Rvalue::UnaryOp(op, operand) => {
            let v = lower_operand(ctx, ins, slots, body, operand, span, callees, diags)?;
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
                    let fat_ty = v.get_type(ctx);
                    if !is_fat_ptr_ty(ctx, fat_ty) {
                        diags.push(span, "`PtrMetadata` is only supported on slices");
                        return None;
                    }
                    let s = as_struct(ctx, fat_ty)?;
                    let len_ty = s.field_ty(1)?;
                    let op = ExtractOp::new(ctx, v, 1, len_ty);
                    let result =
                        pliron::builtin::op_interfaces::OneResultInterface::get_result(&op, ctx);
                    ins.append_op(ctx, &op);
                    Some(result)
                }
            }
        }
        Rvalue::Cast(
            CastKind::IntToInt
            | CastKind::FloatToInt
            | CastKind::IntToFloat
            | CastKind::FloatToFloat
            | CastKind::PtrToPtr
            | CastKind::Transmute
            | CastKind::PointerExposeAddress
            | CastKind::PointerWithExposedProvenance
            | CastKind::Subtype,
            operand,
            _ty,
        ) => {
            let v = lower_operand(ctx, ins, slots, body, operand, span, callees, diags)?;
            let op = CastOp::new(ctx, dest_ty, v);
            let result = pliron::builtin::op_interfaces::OneResultInterface::get_result(&op, ctx);
            ins.append_op(ctx, &op);
            Some(result)
        }
        Rvalue::Cast(CastKind::PointerCoercion(PointerCoercion::MutToConstPointer), operand, _) => {
            lower_operand(ctx, ins, slots, body, operand, span, callees, diags)
        }
        Rvalue::Cast(CastKind::PointerCoercion(PointerCoercion::ArrayToPointer), operand, _) => {
            let v = lower_operand(ctx, ins, slots, body, operand, span, callees, diags)?;
            let op = CastOp::new(ctx, dest_ty, v);
            let result = pliron::builtin::op_interfaces::OneResultInterface::get_result(&op, ctx);
            ins.append_op(ctx, &op);
            Some(result)
        }
        Rvalue::Cast(CastKind::PointerCoercion(PointerCoercion::Unsize), operand, dest_rust_ty) => {
            lower_unsize(
                ctx,
                ins,
                slots,
                body,
                operand,
                dest_ty,
                *dest_rust_ty,
                span,
                callees,
                diags,
            )
        }
        Rvalue::Cast(
            CastKind::PointerCoercion(
                PointerCoercion::ReifyFnPointer(_)
                | PointerCoercion::UnsafeFnPointer
                | PointerCoercion::ClosureFnPointer(_),
            ),
            operand,
            _,
        ) => {
            let v = lower_operand(ctx, ins, slots, body, operand, span, callees, diags)?;
            let op = CastOp::new(ctx, dest_ty, v);
            let result = pliron::builtin::op_interfaces::OneResultInterface::get_result(&op, ctx);
            ins.append_op(ctx, &op);
            Some(result)
        }
        Rvalue::Cast(kind, ..) => {
            diags.push(span, format!("cast kind `{kind:?}` is not yet supported"));
            None
        }
        Rvalue::Aggregate(kind, operands) => {
            use rustc_public::mir::AggregateKind;
            match kind {
                AggregateKind::Adt(def, variant_idx, _, _, _) if def.kind() == AdtKind::Enum => {
                    let discr = def.discriminant_for_variant(*variant_idx);
                    if !is_tagged_enum(ctx, dest_ty) {
                        emit_int_const(ctx, ins, dest_ty, discr.val)
                    } else {
                        let tmp = AllocaOp::new(ctx, dest_ty);
                        let tmp_p = pliron::builtin::op_interfaces::OneResultInterface::get_result(
                            &tmp, ctx,
                        );
                        ins.append_op(ctx, &tmp);
                        let s = as_struct(ctx, dest_ty)?;
                        let tag_ty = s.field_ty(0)?;
                        let tag_ptr = emit_fieldptr(ctx, ins, tmp_p, 0, tag_ty);
                        let tag_v = emit_int_const(ctx, ins, tag_ty, discr.val)?;
                        let store = crate::dialect::StoreOp::new(ctx, tag_ptr, tag_v);
                        ins.append_op(ctx, &store);
                        let vidx = variant_to_usize(*variant_idx);
                        if !operands.is_empty() {
                            let data_ty = s.field_ty(1)?;
                            let data_ptr = emit_fieldptr(ctx, ins, tmp_p, 1, data_ty);
                            let payload_ty = as_union(ctx, data_ty)?.field_ty(vidx)?;
                            let payload_ptr =
                                emit_fieldptr(ctx, ins, data_ptr, vidx as u32, payload_ty);
                            for (i, op) in operands.iter().enumerate() {
                                let fty = as_struct(ctx, payload_ty)
                                    .and_then(|ps| ps.field_ty(i))
                                    .unwrap_or(payload_ty);
                                let fp = emit_fieldptr(ctx, ins, payload_ptr, i as u32, fty);
                                let val =
                                    lower_operand(ctx, ins, slots, body, op, span, callees, diags)?;
                                let store = crate::dialect::StoreOp::new(ctx, fp, val);
                                ins.append_op(ctx, &store);
                            }
                        }
                        let load = crate::dialect::LoadOp::new(ctx, tmp_p, dest_ty);
                        let result = pliron::builtin::op_interfaces::OneResultInterface::get_result(
                            &load, ctx,
                        );
                        ins.append_op(ctx, &load);
                        Some(result)
                    }
                }
                AggregateKind::Tuple
                | AggregateKind::Adt(..)
                | AggregateKind::Array(_)
                | AggregateKind::RawPtr(..) => {
                    let mut fields = Vec::with_capacity(operands.len());
                    for op in operands {
                        fields.push(lower_operand(
                            ctx, ins, slots, body, op, span, callees, diags,
                        )?);
                    }
                    let op = AggregateOp::new(ctx, fields, dest_ty);
                    let result =
                        pliron::builtin::op_interfaces::OneResultInterface::get_result(&op, ctx);
                    ins.append_op(ctx, &op);
                    Some(result)
                }
                other => {
                    diags.push(
                        span,
                        format!("aggregate kind `{other:?}` is not yet supported"),
                    );
                    None
                }
            }
        }
        Rvalue::Discriminant(place) => {
            let p = lower_place(ctx, ins, slots, body, place, span, diags)?;
            let (addr, loaded_ty) = if is_tagged_enum(ctx, p.ty) {
                let tag_ty = as_struct(ctx, p.ty)?.field_ty(0)?;
                (emit_fieldptr(ctx, ins, p.addr, 0, tag_ty), tag_ty)
            } else {
                (p.addr, p.ty)
            };
            let load = crate::dialect::LoadOp::new(ctx, addr, loaded_ty);
            let v = pliron::builtin::op_interfaces::OneResultInterface::get_result(&load, ctx);
            ins.append_op(ctx, &load);
            if loaded_ty == dest_ty {
                Some(v)
            } else {
                let op = CastOp::new(ctx, dest_ty, v);
                let result =
                    pliron::builtin::op_interfaces::OneResultInterface::get_result(&op, ctx);
                ins.append_op(ctx, &op);
                Some(result)
            }
        }
        Rvalue::Repeat(operand, count) => {
            let v = lower_operand(ctx, ins, slots, body, operand, span, callees, diags)?;
            let n = match count.eval_target_usize() {
                Ok(n) => n,
                Err(_) => {
                    diags.push(span, "repeat count could not be evaluated");
                    return None;
                }
            };
            let fields = vec![v; n as usize];
            let op = AggregateOp::new(ctx, fields, dest_ty);
            let result = pliron::builtin::op_interfaces::OneResultInterface::get_result(&op, ctx);
            ins.append_op(ctx, &op);
            Some(result)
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

fn lower_ref(
    ctx: &mut Context,
    ins: &mut OpInserter,
    slots: &HashMap<Local, (Value, TypeHandle)>,
    body: &Body,
    place: &Place,
    dest_ty: TypeHandle,
    span: rustc_public::ty::Span,
    diags: &mut Diagnostics,
) -> Option<Value> {
    let p = lower_place(ctx, ins, slots, body, place, span, diags)?;
    if is_fat_slice_ty(ctx, dest_ty) {
        if let Some(len) = p.slice_len {
            let op = AggregateOp::new(ctx, vec![p.addr, len], dest_ty);
            let result = pliron::builtin::op_interfaces::OneResultInterface::get_result(&op, ctx);
            ins.append_op(ctx, &op);
            return Some(result);
        }
        if let Some(a) = as_array(ctx, p.ty) {
            let len = a.len();
            let elem = a.elem_type();
            let zero = emit_usize_const(ctx, ins, 0);
            let idx = IdxPtrOp::new(ctx, p.addr, zero, PtrType::get(ctx, elem).into());
            let data = pliron::builtin::op_interfaces::OneResultInterface::get_result(&idx, ctx);
            ins.append_op(ctx, &idx);
            let len_v = emit_usize_const(ctx, ins, len);
            let op = AggregateOp::new(ctx, vec![data, len_v], dest_ty);
            let result = pliron::builtin::op_interfaces::OneResultInterface::get_result(&op, ctx);
            ins.append_op(ctx, &op);
            return Some(result);
        }
    }
    Some(p.addr)
}

fn lower_unsize(
    ctx: &mut Context,
    ins: &mut OpInserter,
    slots: &HashMap<Local, (Value, TypeHandle)>,
    body: &Body,
    operand: &MirOperand,
    dest_ty: TypeHandle,
    dest_rust_ty: Ty,
    span: rustc_public::ty::Span,
    callees: &mut Vec<Instance>,
    diags: &mut Diagnostics,
) -> Option<Value> {
    let src = lower_operand(ctx, ins, slots, body, operand, span, callees, diags)?;
    if is_fat_dyn_ty(ctx, dest_ty) {
        return lower_unsize_dyn(
            ctx,
            ins,
            src,
            dest_ty,
            dest_rust_ty,
            operand,
            body,
            span,
            callees,
            diags,
        );
    }
    if !is_fat_slice_ty(ctx, dest_ty) {
        diags.push(
            span,
            "only array-to-slice and thin-to-dyn unsizing are supported",
        );
        return None;
    }
    let src_ty = match operand.ty(body.locals()) {
        Ok(t) => ty_to_type_handle(ctx, t, span, diags)?,
        Err(_) => {
            diags.push(span, "could not type the unsize source");
            return None;
        }
    };
    let array_ty = match as_ptr_elem(ctx, src_ty) {
        Some(t) => t,
        None => {
            diags.push(span, "unsize source is not a pointer to an array");
            return None;
        }
    };
    let Some(arr) = as_array(ctx, array_ty) else {
        diags.push(span, "unsize source is not a pointer to an array");
        return None;
    };
    let zero = emit_usize_const(ctx, ins, 0);
    let idx = IdxPtrOp::new(ctx, src, zero, PtrType::get(ctx, arr.elem_type()).into());
    let data = pliron::builtin::op_interfaces::OneResultInterface::get_result(&idx, ctx);
    ins.append_op(ctx, &idx);
    let len_v = emit_usize_const(ctx, ins, arr.len());
    let op = AggregateOp::new(ctx, vec![data, len_v], dest_ty);
    let result = pliron::builtin::op_interfaces::OneResultInterface::get_result(&op, ctx);
    ins.append_op(ctx, &op);
    Some(result)
}

fn lower_unsize_dyn(
    ctx: &mut Context,
    ins: &mut OpInserter,
    src: Value,
    dest_ty: TypeHandle,
    dest_rust_ty: Ty,
    operand: &MirOperand,
    body: &Body,
    span: rustc_public::ty::Span,
    callees: &mut Vec<Instance>,
    diags: &mut Diagnostics,
) -> Option<Value> {
    let src_rust = match operand.ty(body.locals()) {
        Ok(t) => t,
        Err(_) => {
            diags.push(span, "could not type the dyn unsize source");
            return None;
        }
    };
    let src_pointee = match src_rust.kind() {
        TyKind::RigidTy(RigidTy::Ref(_, t, _)) | TyKind::RigidTy(RigidTy::RawPtr(t, _)) => t,
        other => {
            diags.push(
                span,
                format!("dyn unsize source `{other:?}` is not a pointer"),
            );
            return None;
        }
    };
    let dest_pointee = match dest_rust_ty.kind() {
        TyKind::RigidTy(RigidTy::Ref(_, t, _)) | TyKind::RigidTy(RigidTy::RawPtr(t, _)) => t,
        other => {
            diags.push(
                span,
                format!("dyn unsize dest `{other:?}` is not a pointer"),
            );
            return None;
        }
    };
    let Some(principal) = dest_pointee.kind().trait_principal() else {
        diags.push(
            span,
            "dyn unsize without a principal trait is not yet supported",
        );
        return None;
    };
    let trait_ref = principal.skip_binder().with_self_ty(src_pointee);
    let entries = trait_ref.vtable_entries();
    let byte: TypeHandle = IntegerType::get(ctx, 8, Signedness::Unsigned).into();
    let ptr_ty: TypeHandle = PtrType::get(ctx, byte).into();
    let layout = match src_pointee.layout() {
        Ok(l) => l.shape(),
        Err(_) => {
            diags.push(span, "could not compute layout for dyn unsize source");
            return None;
        }
    };
    let mut slots = Vec::with_capacity(entries.len());
    for entry in entries {
        let ptr_val = match entry {
            VtblEntry::MetadataDropInPlace | VtblEntry::Vacant | VtblEntry::TraitVPtr(_) => {
                let zero = emit_usize_const(ctx, ins, 0);
                let op = CastOp::new(ctx, ptr_ty, zero);
                let r = pliron::builtin::op_interfaces::OneResultInterface::get_result(&op, ctx);
                ins.append_op(ctx, &op);
                r
            }
            VtblEntry::MetadataSize => {
                let v = emit_usize_const(ctx, ins, layout.size.bytes() as u64);
                let op = CastOp::new(ctx, ptr_ty, v);
                let r = pliron::builtin::op_interfaces::OneResultInterface::get_result(&op, ctx);
                ins.append_op(ctx, &op);
                r
            }
            VtblEntry::MetadataAlign => {
                let v = emit_usize_const(ctx, ins, layout.abi_align);
                let op = CastOp::new(ctx, ptr_ty, v);
                let r = pliron::builtin::op_interfaces::OneResultInterface::get_result(&op, ctx);
                ins.append_op(ctx, &op);
                r
            }
            VtblEntry::Method(instance) => {
                if !matches!(
                    instance.kind,
                    InstanceKind::Virtual { .. } | InstanceKind::LlvmIntrinsic
                ) {
                    callees.push(instance);
                }
                let name = IdentifierAttr::new(ident(instance.mangled_name().as_str()));
                let op = FnAddrOp::new(ctx, name, ptr_ty);
                let r = pliron::builtin::op_interfaces::OneResultInterface::get_result(&op, ctx);
                ins.append_op(ctx, &op);
                r
            }
        };
        slots.push(ptr_val);
    }
    if slots.is_empty() {
        diags.push(span, "empty vtable");
        return None;
    }
    let arr_ty: TypeHandle = ArrayType::get(ctx, ptr_ty, slots.len() as u64).into();
    let agg = AggregateOp::new(ctx, slots, arr_ty);
    let arr = pliron::builtin::op_interfaces::OneResultInterface::get_result(&agg, ctx);
    ins.append_op(ctx, &agg);
    let vtable_arr = emit_addr_of(ctx, ins, arr, arr_ty);
    let zero = emit_usize_const(ctx, ins, 0);
    let first_ty: TypeHandle = PtrType::get(ctx, ptr_ty).into();
    let first = IdxPtrOp::new(ctx, vtable_arr, zero, first_ty);
    let first_v = pliron::builtin::op_interfaces::OneResultInterface::get_result(&first, ctx);
    ins.append_op(ctx, &first);
    let vt_cast = CastOp::new(ctx, ptr_ty, first_v);
    let vtable = pliron::builtin::op_interfaces::OneResultInterface::get_result(&vt_cast, ctx);
    ins.append_op(ctx, &vt_cast);
    let data = if src.get_type(ctx) == ptr_ty {
        src
    } else {
        let op = CastOp::new(ctx, ptr_ty, src);
        let r = pliron::builtin::op_interfaces::OneResultInterface::get_result(&op, ctx);
        ins.append_op(ctx, &op);
        r
    };
    let op = AggregateOp::new(ctx, vec![data, vtable], dest_ty);
    let result = pliron::builtin::op_interfaces::OneResultInterface::get_result(&op, ctx);
    ins.append_op(ctx, &op);
    Some(result)
}

fn emit_cmp(
    ctx: &mut Context,
    ins: &mut OpInserter,
    dest_ty: TypeHandle,
    lhs: Value,
    rhs: Value,
) -> Option<Value> {
    let bool_ty: TypeHandle = IntegerType::get(ctx, 1, Signedness::Signless).into();
    let gt = BinOp::new(ctx, BinOpKind::Gt, bool_ty, lhs, rhs);
    let lt = BinOp::new(ctx, BinOpKind::Lt, bool_ty, lhs, rhs);
    let gt_v = pliron::builtin::op_interfaces::OneResultInterface::get_result(&gt, ctx);
    let lt_v = pliron::builtin::op_interfaces::OneResultInterface::get_result(&lt, ctx);
    ins.append_op(ctx, &gt);
    ins.append_op(ctx, &lt);
    let gt_c = CastOp::new(ctx, dest_ty, gt_v);
    let lt_c = CastOp::new(ctx, dest_ty, lt_v);
    let gt_i = pliron::builtin::op_interfaces::OneResultInterface::get_result(&gt_c, ctx);
    let lt_i = pliron::builtin::op_interfaces::OneResultInterface::get_result(&lt_c, ctx);
    ins.append_op(ctx, &gt_c);
    ins.append_op(ctx, &lt_c);
    let sub = BinOp::new(ctx, BinOpKind::Sub, dest_ty, gt_i, lt_i);
    let result = pliron::builtin::op_interfaces::OneResultInterface::get_result(&sub, ctx);
    ins.append_op(ctx, &sub);
    Some(result)
}

fn binop_kind(
    op: MirBinOp,
    span: rustc_public::ty::Span,
    diags: &mut Diagnostics,
) -> Option<BinOpKind> {
    Some(match op {
        MirBinOp::Add | MirBinOp::AddUnchecked => BinOpKind::Add,
        MirBinOp::Sub | MirBinOp::SubUnchecked => BinOpKind::Sub,
        MirBinOp::Mul | MirBinOp::MulUnchecked => BinOpKind::Mul,
        MirBinOp::Div => BinOpKind::Div,
        MirBinOp::Rem => BinOpKind::Rem,
        MirBinOp::BitXor => BinOpKind::BitXor,
        MirBinOp::BitAnd => BinOpKind::BitAnd,
        MirBinOp::BitOr => BinOpKind::BitOr,
        MirBinOp::Shl | MirBinOp::ShlUnchecked => BinOpKind::Shl,
        MirBinOp::Shr | MirBinOp::ShrUnchecked => BinOpKind::Shr,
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

fn emit_fn_addr(
    ctx: &mut Context,
    ins: &mut OpInserter,
    def: rustc_public::ty::FnDef,
    args: rustc_public::ty::GenericArgs,
    span: rustc_public::ty::Span,
    callees: &mut Vec<Instance>,
    diags: &mut Diagnostics,
) -> Option<Value> {
    let inst =
        match Instance::resolve_for_fn_ptr(def, &args).or_else(|_| Instance::resolve(def, &args)) {
            Ok(i) => i,
            Err(_) => {
                diags.push(span, "could not resolve function pointer constant");
                return None;
            }
        };
    if !matches!(
        inst.kind,
        InstanceKind::Virtual { .. } | InstanceKind::LlvmIntrinsic
    ) {
        callees.push(inst);
    }
    let byte: TypeHandle = IntegerType::get(ctx, 8, Signedness::Unsigned).into();
    let ptr_ty: TypeHandle = PtrType::get(ctx, byte).into();
    let name = IdentifierAttr::new(ident(inst.mangled_name().as_str()));
    let op = FnAddrOp::new(ctx, name, ptr_ty);
    let result = pliron::builtin::op_interfaces::OneResultInterface::get_result(&op, ctx);
    ins.append_op(ctx, &op);
    Some(result)
}

fn lower_operand(
    ctx: &mut Context,
    ins: &mut OpInserter,
    slots: &HashMap<Local, (Value, TypeHandle)>,
    body: &Body,
    operand: &MirOperand,
    span: rustc_public::ty::Span,
    callees: &mut Vec<Instance>,
    diags: &mut Diagnostics,
) -> Option<Value> {
    match operand {
        MirOperand::Copy(place) | MirOperand::Move(place) => {
            let p = lower_place(ctx, ins, slots, body, place, span, diags)?;
            let load = crate::dialect::LoadOp::new(ctx, p.addr, p.ty);
            let result = pliron::builtin::op_interfaces::OneResultInterface::get_result(&load, ctx);
            ins.append_op(ctx, &load);
            Some(result)
        }
        MirOperand::Constant(c) => lower_const(ctx, ins, body, c, span, callees, diags),
        MirOperand::RuntimeChecks(_) => Some(emit_bool_const(ctx, ins, true)),
    }
}

fn lower_const(
    ctx: &mut Context,
    ins: &mut OpInserter,
    _body: &Body,
    c: &ConstOperand,
    span: rustc_public::ty::Span,
    callees: &mut Vec<Instance>,
    diags: &mut Diagnostics,
) -> Option<Value> {
    let ty = c.ty();
    if let TyKind::RigidTy(RigidTy::FnDef(def, args)) = ty.kind() {
        return emit_fn_addr(ctx, ins, def, args, span, callees, diags);
    }
    match ty.kind() {
        TyKind::RigidTy(RigidTy::Float(
            ft @ (FloatTy::F16 | FloatTy::F32 | FloatTy::F64 | FloatTy::F128),
        )) => {
            let bits_width = match ft {
                FloatTy::F16 => 16u32,
                FloatTy::F32 => 32u32,
                FloatTy::F64 => 64u32,
                FloatTy::F128 => 128u32,
            };
            let bits = match c.const_.kind() {
                ConstantKind::Allocated(alloc) => {
                    let bytes = match alloc.raw_bytes() {
                        Ok(b) => b,
                        Err(_) => {
                            diags.push(span, "float constant bytes could not be read");
                            return None;
                        }
                    };
                    read_float_bits(&bytes, bits_width, span, diags)?
                }
                ConstantKind::ZeroSized => 0u128,
                _ => {
                    diags.push(span, "unsupported float constant kind");
                    return None;
                }
            };
            let int_ty = IntegerType::get(ctx, bits_width, Signedness::Unsigned);
            let attr = IntegerAttr::new(int_ty, APInt::from_u128(bits, bw(bits_width as usize)));
            let result_ty = ty_to_type_handle(ctx, ty, span, diags)?;
            let op = FloatConstOp::new(ctx, attr, result_ty);
            let result = pliron::builtin::op_interfaces::OneResultInterface::get_result(&op, ctx);
            ins.append_op(ctx, &op);
            Some(result)
        }
        TyKind::RigidTy(RigidTy::Bool)
        | TyKind::RigidTy(RigidTy::Int(_))
        | TyKind::RigidTy(RigidTy::Uint(_))
        | TyKind::RigidTy(RigidTy::Char) => {
            let signedness = match ty.kind() {
                TyKind::RigidTy(RigidTy::Bool) => Signedness::Signless,
                TyKind::RigidTy(RigidTy::Int(_)) => Signedness::Signed,
                _ => Signedness::Unsigned,
            };
            let width = match ty.kind() {
                TyKind::RigidTy(RigidTy::Bool) => 1u32,
                TyKind::RigidTy(RigidTy::Int(t)) => (t.num_bytes() * 8) as u32,
                TyKind::RigidTy(RigidTy::Uint(t)) => (t.num_bytes() * 8) as u32,
                TyKind::RigidTy(RigidTy::Char) => 32u32,
                _ => unreachable!(),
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
            let attr = IntegerAttr::new(int_ty, APInt::from_u128(raw, bw(width as usize)));
            let const_op = ConstOp::new(ctx, attr);
            let result =
                pliron::builtin::op_interfaces::OneResultInterface::get_result(&const_op, ctx);
            ins.append_op(ctx, &const_op);
            Some(result)
        }
        TyKind::RigidTy(RigidTy::Ref(_, inner, _)) => match c.const_.kind() {
            ConstantKind::Allocated(alloc) if is_strlike_const_ty(ty) => {
                let bytes = match allocated_pointee_bytes(&alloc) {
                    Some(b) => b,
                    None => {
                        diags.push(span, "string constant bytes could not be read");
                        return None;
                    }
                };
                let result_ty = ty_to_type_handle(ctx, ty, span, diags)?;
                let op = StrConstOp::new(ctx, bytes, result_ty);
                let result =
                    pliron::builtin::op_interfaces::OneResultInterface::get_result(&op, ctx);
                ins.append_op(ctx, &op);
                Some(result)
            }
            ConstantKind::ZeroSized if is_strlike_const_ty(ty) => {
                let result_ty = ty_to_type_handle(ctx, ty, span, diags)?;
                let op = StrConstOp::new(ctx, Vec::new(), result_ty);
                let result =
                    pliron::builtin::op_interfaces::OneResultInterface::get_result(&op, ctx);
                ins.append_op(ctx, &op);
                Some(result)
            }
            ConstantKind::Allocated(alloc) => {
                let pointee = match ref_pointee_alloc(&alloc) {
                    Some(a) => a,
                    None => {
                        diags.push(span, "reference constant has no pointee allocation");
                        return None;
                    }
                };
                let val = lower_alloc_as_ty(ctx, ins, inner, &pointee, span, diags)?;
                let inner_ty = ty_to_type_handle(ctx, inner, span, diags)?;
                Some(emit_addr_of(ctx, ins, val, inner_ty))
            }
            ConstantKind::ZeroSized => {
                let inner_ty = ty_to_type_handle(ctx, inner, span, diags)?;
                if !is_zst_type(ctx, inner_ty) {
                    diags.push(span, "zero-sized reference constant to a non-ZST");
                    return None;
                }
                let op = AggregateOp::new(ctx, vec![], inner_ty);
                let val = pliron::builtin::op_interfaces::OneResultInterface::get_result(&op, ctx);
                ins.append_op(ctx, &op);
                Some(emit_addr_of(ctx, ins, val, inner_ty))
            }
            _ => {
                diags.push(span, "unsupported reference constant kind");
                None
            }
        },
        other => {
            let result_ty = ty_to_type_handle(ctx, ty, span, diags)?;
            if is_zst_type(ctx, result_ty) {
                match c.const_.kind() {
                    ConstantKind::ZeroSized | ConstantKind::Allocated(_) => {
                        let op = AggregateOp::new(ctx, vec![], result_ty);
                        let result = pliron::builtin::op_interfaces::OneResultInterface::get_result(
                            &op, ctx,
                        );
                        ins.append_op(ctx, &op);
                        Some(result)
                    }
                    _ => {
                        diags.push(
                            span,
                            format!("unsupported constant type `{other:?}` is not yet supported"),
                        );
                        None
                    }
                }
            } else if let ConstantKind::Allocated(alloc) = c.const_.kind() {
                let bytes = match alloc.raw_bytes() {
                    Ok(b) => b,
                    Err(_) => {
                        let n = ty
                            .layout()
                            .ok()
                            .map(|l| l.shape().size.bytes())
                            .unwrap_or(0);
                        vec![0u8; n]
                    }
                };
                let op = StrConstOp::new(ctx, bytes, result_ty);
                let result =
                    pliron::builtin::op_interfaces::OneResultInterface::get_result(&op, ctx);
                ins.append_op(ctx, &op);
                Some(result)
            } else {
                diags.push(
                    span,
                    format!("unsupported constant type `{other:?}` is not yet supported"),
                );
                None
            }
        }
    }
}

fn emit_addr_of(ctx: &mut Context, ins: &mut OpInserter, val: Value, elem_ty: TypeHandle) -> Value {
    let alloca = AllocaOp::new(ctx, elem_ty);
    let ptr = pliron::builtin::op_interfaces::OneResultInterface::get_result(&alloca, ctx);
    ins.append_op(ctx, &alloca);
    let store = crate::dialect::StoreOp::new(ctx, ptr, val);
    ins.append_op(ctx, &store);
    ptr
}

fn ref_pointee_alloc(alloc: &rustc_public::ty::Allocation) -> Option<rustc_public::ty::Allocation> {
    let (_, rustc_public::ty::Prov(id)) = alloc.provenance.ptrs.first()?;
    match GlobalAlloc::from(*id) {
        GlobalAlloc::Memory(inner) => Some(inner),
        _ => None,
    }
}

fn lower_alloc_as_ty(
    ctx: &mut Context,
    ins: &mut OpInserter,
    ty: Ty,
    alloc: &rustc_public::ty::Allocation,
    span: rustc_public::ty::Span,
    diags: &mut Diagnostics,
) -> Option<Value> {
    match ty.kind() {
        TyKind::RigidTy(RigidTy::Bool)
        | TyKind::RigidTy(RigidTy::Int(_))
        | TyKind::RigidTy(RigidTy::Uint(_))
        | TyKind::RigidTy(RigidTy::Char) => {
            let dest_ty = ty_to_type_handle(ctx, ty, span, diags)?;
            let raw = match alloc.read_uint() {
                Ok(v) => v,
                Err(_) => {
                    diags.push(span, "integer pointee constant could not be read");
                    return None;
                }
            };
            emit_int_const(ctx, ins, dest_ty, raw)
        }
        TyKind::RigidTy(RigidTy::Float(ft)) => {
            let bits_width = match ft {
                FloatTy::F16 => 16u32,
                FloatTy::F32 => 32u32,
                FloatTy::F64 => 64u32,
                FloatTy::F128 => 128u32,
            };
            let bytes = match alloc.raw_bytes() {
                Ok(b) => b,
                Err(_) => {
                    diags.push(span, "float pointee bytes could not be read");
                    return None;
                }
            };
            let bits = read_float_bits(&bytes, bits_width, span, diags)?;
            let int_ty = IntegerType::get(ctx, bits_width, Signedness::Unsigned);
            let attr = IntegerAttr::new(int_ty, APInt::from_u128(bits, bw(bits_width as usize)));
            let result_ty = ty_to_type_handle(ctx, ty, span, diags)?;
            let op = FloatConstOp::new(ctx, attr, result_ty);
            let result = pliron::builtin::op_interfaces::OneResultInterface::get_result(&op, ctx);
            ins.append_op(ctx, &op);
            Some(result)
        }
        TyKind::RigidTy(RigidTy::Ref(_, _, _)) if is_strlike_const_ty(ty) => {
            let bytes = allocated_pointee_bytes(alloc)?;
            let result_ty = ty_to_type_handle(ctx, ty, span, diags)?;
            let op = StrConstOp::new(ctx, bytes, result_ty);
            let result = pliron::builtin::op_interfaces::OneResultInterface::get_result(&op, ctx);
            ins.append_op(ctx, &op);
            Some(result)
        }
        TyKind::RigidTy(RigidTy::Ref(_, inner, _)) => {
            let pointee = ref_pointee_alloc(alloc)?;
            let val = lower_alloc_as_ty(ctx, ins, inner, &pointee, span, diags)?;
            let inner_ty = ty_to_type_handle(ctx, inner, span, diags)?;
            Some(emit_addr_of(ctx, ins, val, inner_ty))
        }
        _ => {
            let dest_ty = ty_to_type_handle(ctx, ty, span, diags)?;
            if is_zst_type(ctx, dest_ty) {
                let op = AggregateOp::new(ctx, vec![], dest_ty);
                let result =
                    pliron::builtin::op_interfaces::OneResultInterface::get_result(&op, ctx);
                ins.append_op(ctx, &op);
                Some(result)
            } else {
                diags.push(
                    span,
                    format!("unsupported pointee constant type `{ty:?}` is not yet supported"),
                );
                None
            }
        }
    }
}

fn is_zst_type(ctx: &Context, ty: TypeHandle) -> bool {
    if let Some(s) = as_struct(ctx, ty) {
        return s.fields().all(|(_, f)| is_zst_type(ctx, f));
    }
    if let Some(u) = as_union(ctx, ty) {
        return u.fields().all(|(_, f)| is_zst_type(ctx, f));
    }
    false
}

fn is_strlike_const_ty(ty: Ty) -> bool {
    match ty.kind() {
        TyKind::RigidTy(RigidTy::Ref(_, inner, _)) => {
            is_str_or_byte_slice(inner) || is_byte_array(inner) || is_strlike_const_ty(inner)
        }
        _ => false,
    }
}

fn is_str_or_byte_slice(inner: Ty) -> bool {
    match inner.kind() {
        TyKind::RigidTy(RigidTy::Str) => true,
        TyKind::RigidTy(RigidTy::Slice(elem)) => {
            matches!(
                elem.kind(),
                TyKind::RigidTy(RigidTy::Uint(rustc_public::ty::UintTy::U8))
            )
        }
        _ => false,
    }
}

fn is_byte_array(inner: Ty) -> bool {
    matches!(
        inner.kind(),
        TyKind::RigidTy(RigidTy::Array(elem, _))
            if matches!(elem.kind(), TyKind::RigidTy(RigidTy::Uint(rustc_public::ty::UintTy::U8)))
    )
}

fn allocated_pointee_bytes(alloc: &rustc_public::ty::Allocation) -> Option<Vec<u8>> {
    if let Some((_, rustc_public::ty::Prov(id))) = alloc.provenance.ptrs.first() {
        return match GlobalAlloc::from(*id) {
            GlobalAlloc::Memory(inner) => {
                if inner.provenance.ptrs.is_empty() {
                    inner.raw_bytes().ok()
                } else {
                    allocated_pointee_bytes(&inner)
                }
            }
            _ => None,
        };
    }
    alloc.raw_bytes().ok()
}

fn read_float_bits(
    bytes: &[u8],
    bits_width: u32,
    span: rustc_public::ty::Span,
    diags: &mut Diagnostics,
) -> Option<u128> {
    let n = (bits_width / 8) as usize;
    if bytes.len() != n || n > 16 {
        diags.push(span, "float constant has unexpected size");
        return None;
    }
    let mut buf = [0u8; 16];
    match MachineInfo::target_endianness() {
        Endian::Little => buf[..n].copy_from_slice(bytes),
        Endian::Big => buf[16 - n..].copy_from_slice(bytes),
    }
    Some(match MachineInfo::target_endianness() {
        Endian::Little => u128::from_le_bytes(buf),
        Endian::Big => u128::from_be_bytes(buf),
    })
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
            let Some(discr_v) = lower_operand(ctx, ins, slots, body, discr, span, callees, diags)
            else {
                return false;
            };
            let branches: Vec<(u128, BasicBlockIdx)> = targets.branches().collect();
            if branches.len() == 1 && branches[0].0 == 0 {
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
            unwind: _,
        } => {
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
                let Some(v) = lower_operand(ctx, ins, slots, body, a, span, callees, diags) else {
                    return false;
                };
                arg_vals.push(v);
            }
            let dest_is_unit = matches!(
                destination.ty(body.locals()).ok().map(|t| t.kind()),
                Some(TyKind::RigidTy(RigidTy::Tuple(fs))) if fs.is_empty()
            );
            let dest_is_never = matches!(
                destination.ty(body.locals()).ok().map(|t| t.kind()),
                Some(TyKind::RigidTy(RigidTy::Never))
            );
            let is_void_call = dest_is_unit || dest_is_never || target.is_none();
            if let InstanceKind::Virtual { idx } = callee_instance.kind {
                let Some(recv) = arg_vals.first().copied() else {
                    diags.push(span, "virtual call with no receiver");
                    return false;
                };
                let recv_ty = recv.get_type(ctx);
                let Some(s) = as_struct(ctx, recv_ty).filter(|_| is_fat_dyn_ty(ctx, recv_ty))
                else {
                    diags.push(span, "virtual call receiver is not a `dyn` fat pointer");
                    return false;
                };
                let Some(data_ty) = s.field_ty(0) else {
                    diags.push(span, "dyn fat pointer is missing a data pointer");
                    return false;
                };
                let Some(vt_ty) = s.field_ty(1) else {
                    diags.push(span, "dyn fat pointer is missing a vtable pointer");
                    return false;
                };
                let data_op = ExtractOp::new(ctx, recv, 0, data_ty);
                let vt_op = ExtractOp::new(ctx, recv, 1, vt_ty);
                let data =
                    pliron::builtin::op_interfaces::OneResultInterface::get_result(&data_op, ctx);
                let vtable =
                    pliron::builtin::op_interfaces::OneResultInterface::get_result(&vt_op, ctx);
                ins.append_op(ctx, &data_op);
                ins.append_op(ctx, &vt_op);
                let mut call_args = vec![data];
                call_args.extend_from_slice(&arg_vals[1..]);
                if is_void_call {
                    let call = ICallVoidOp::new(ctx, vtable, idx as u32, call_args);
                    ins.append_op(ctx, &call);
                } else {
                    let Some(dest) = lower_place(ctx, ins, slots, body, destination, span, diags)
                    else {
                        return false;
                    };
                    let call = ICallOp::new(ctx, vtable, idx as u32, call_args, dest.ty);
                    let result =
                        pliron::builtin::op_interfaces::OneResultInterface::get_result(&call, ctx);
                    ins.append_op(ctx, &call);
                    let store = crate::dialect::StoreOp::new(ctx, dest.addr, result);
                    ins.append_op(ctx, &store);
                }
            } else {
                let callee_attr =
                    IdentifierAttr::new(ident(callee_instance.mangled_name().as_str()));
                if is_void_call {
                    let call = CallVoidOp::new(ctx, callee_attr, arg_vals);
                    ins.append_op(ctx, &call);
                } else {
                    let Some(dest) = lower_place(ctx, ins, slots, body, destination, span, diags)
                    else {
                        return false;
                    };
                    let call = CallOp::new(ctx, callee_attr, arg_vals, dest.ty);
                    let result =
                        pliron::builtin::op_interfaces::OneResultInterface::get_result(&call, ctx);
                    ins.append_op(ctx, &call);
                    let store = crate::dialect::StoreOp::new(ctx, dest.addr, result);
                    ins.append_op(ctx, &store);
                }
                callees.push(callee_instance);
            }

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
        TerminatorKind::Drop { target, .. } => {
            let br = BranchOp::new(ctx, blocks[*target]);
            ins.append_op(ctx, &br);
            true
        }
        TerminatorKind::Resume | TerminatorKind::Abort => {
            let op = UnreachableOp::new(ctx);
            ins.append_op(ctx, &op);
            true
        }
        TerminatorKind::Assert {
            cond,
            expected,
            target,
            unwind: _,
            ..
        } => {
            let Some(cond_v) = lower_operand(ctx, ins, slots, body, cond, span, callees, diags)
            else {
                return false;
            };
            let op = AssertOp::new(ctx, cond_v, *expected, blocks[*target]);
            ins.append_op(ctx, &op);
            true
        }
        TerminatorKind::InlineAsm {
            template,
            operands,
            options,
            destination,
            ..
        } => {
            let mut parsed = Vec::with_capacity(operands.len());
            for op in operands {
                let mut p = asm::parse_operand_raw(&op.raw_rpr);
                p.has_place = op.out_place.is_some();
                p.has_value = op.in_value.is_some();
                parsed.push(p);
            }
            let plan = match asm::plan(template, &parsed, options, pointer_bits() == 64) {
                Ok(p) => p,
                Err(msg) => {
                    diags.push(span, msg);
                    return false;
                }
            };
            let mut vals = Vec::new();
            for slot in &plan.outputs {
                let op = &operands[slot.rust_idx];
                if let Some(place) = &op.out_place {
                    let Some(p) = lower_place(ctx, ins, slots, body, place, span, diags) else {
                        return false;
                    };
                    if parsed[slot.rust_idx].kind == asm::OpKind::InOut {
                        if let Some(v) = &op.in_value {
                            let Some(init) =
                                lower_operand(ctx, ins, slots, body, v, span, callees, diags)
                            else {
                                return false;
                            };
                            let store = crate::dialect::StoreOp::new(ctx, p.addr, init);
                            ins.append_op(ctx, &store);
                        }
                    }
                    vals.push(p.addr);
                } else {
                    let ty: TypeHandle = IntegerType::get(ctx, 8, Signedness::Unsigned).into();
                    let tmp = AllocaOp::new(ctx, ty);
                    let addr =
                        pliron::builtin::op_interfaces::OneResultInterface::get_result(&tmp, ctx);
                    ins.append_op(ctx, &tmp);
                    if parsed[slot.rust_idx].kind == asm::OpKind::InOut {
                        if let Some(v) = &op.in_value {
                            let Some(init) =
                                lower_operand(ctx, ins, slots, body, v, span, callees, diags)
                            else {
                                return false;
                            };
                            let store = crate::dialect::StoreOp::new(ctx, addr, init);
                            ins.append_op(ctx, &store);
                        }
                    }
                    vals.push(addr);
                }
            }
            for slot in &plan.inputs {
                let op = &operands[slot.rust_idx];
                let Some(v) = op.in_value.as_ref() else {
                    diags.push(span, "asm input operand is missing a value");
                    return false;
                };
                let Some(val) = lower_operand(ctx, ins, slots, body, v, span, callees, diags)
                else {
                    return false;
                };
                vals.push(val);
            }
            let (tmpl, cons, clob, nouts) = asm::encode_slots(&plan);
            let dest = destination.map(|d| blocks[d]);
            let asm_op = AsmOp::new(
                ctx,
                vals,
                dest,
                tmpl.into_bytes(),
                cons.into_bytes(),
                clob.into_bytes(),
                nouts,
            );
            ins.append_op(ctx, &asm_op);
            true
        }
    }
}
