//! Emits ANSI-ish C source (uses `<stdint.h>`/`<stdbool.h>`/`<stdlib.h>` and, when
//! available, GCC's `__builtin_unreachable`) from a module of `rc`-dialect [`FuncOp`]s.

use crate::dialect::{
    AggregateOp, AllocaOp, ArrayType, AsmOp, AssertOp, BinOp, BinOpKind, BranchOp, CallOp,
    CallVoidOp, CastOp, CheckedBinOp, CondBranchOp, ConstOp, ExtractOp, F128Type, FieldPtrOp,
    FloatConstOp, FnAddrOp, ICallOp, ICallVoidOp, IdxPtrOp, LoadOp, NegOp, NotOp, PtrType,
    ReturnOp, StoreOp, StrConstOp, StructType, SwitchOp, UnionType, UnreachableOp,
};
use pliron::{
    basic_block::BasicBlock,
    builtin::{
        op_interfaces::{
            OneOpdInterface, OneRegionInterface, OneResultInterface, OptionalOpdInterface,
            SymbolOpInterface,
        },
        ops::{FuncOp, ModuleOp},
        type_interfaces::FunctionTypeInterface,
        types::{FP16Type, FP32Type, FP64Type, FunctionType, IntegerType, Signedness},
    },
    context::{Context, Ptr},
    identifier::Identifier,
    linked_list::ContainsLinkedList,
    op::Op,
    operation::Operation,
    printable::Printable,
    r#type::{TypeHandle, Typed},
    value::Value,
};
use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;

pub fn emit_module(ctx: &Context, module: ModuleOp) -> String {
    let region = OneRegionInterface::get_region(&module, ctx);
    let block = region.deref(ctx).get_head().expect("module has one block");

    let mut func_ops = Vec::new();
    for op_ptr in block.deref(ctx).iter(ctx) {
        if let Some(f) = Operation::get_op::<FuncOp>(op_ptr, ctx) {
            func_ops.push(f);
        }
    }

    let mut out = String::new();
    out.push_str(
        "#include <stdint.h>\n#include <stdbool.h>\n#include <stdlib.h>\n#include <limits.h>\n#include <string.h>\n\n",
    );

    let mut typedefs = String::new();
    let mut seen = HashSet::new();
    for f in &func_ops {
        collect_func_types(ctx, f, &mut typedefs, &mut seen);
    }
    out.push_str(&typedefs);
    if !typedefs.is_empty() {
        out.push('\n');
    }

    let defined: HashSet<String> = func_ops
        .iter()
        .map(|f| f.get_symbol_name(ctx).to_string())
        .collect();
    for f in &func_ops {
        writeln!(out, "{};", signature(ctx, f)).unwrap();
    }
    for proto in extern_prototypes(ctx, &func_ops, &defined) {
        writeln!(out, "{proto};").unwrap();
    }
    out.push('\n');

    for f in &func_ops {
        emit_function(ctx, f, &mut out);
        out.push('\n');
    }
    out
}

fn collect_func_types(ctx: &Context, f: &FuncOp, out: &mut String, seen: &mut HashSet<String>) {
    let ty_handle = f.get_type(ctx);
    let ty_ref = ty_handle.deref(ctx);
    let func_ty = ty_ref
        .downcast_ref::<FunctionType>()
        .expect("FuncOp type is a FunctionType");
    for ty in func_ty.arg_types().iter().chain(func_ty.res_types().iter()) {
        emit_typedefs(ctx, *ty, out, seen);
    }
    let region = OneRegionInterface::get_region(f, ctx);
    for b in region.deref(ctx).iter(ctx) {
        for op_ptr in b.deref(ctx).iter(ctx) {
            let opr = op_ptr.deref(ctx);
            for i in 0..opr.get_num_results() {
                emit_typedefs(ctx, opr.get_result(i).get_type(ctx), out, seen);
            }
            for operand in opr.operands() {
                emit_typedefs(ctx, operand.get_type(ctx), out, seen);
            }
            drop(opr);
            if let Some(alloca) = Operation::get_op::<AllocaOp>(op_ptr, ctx) {
                if let Some(elem) = alloca.get_attr_elem_ty(ctx) {
                    emit_typedefs(ctx, elem.get_type(ctx), out, seen);
                }
            }
        }
    }
}

fn emit_typedefs(ctx: &Context, ty: TypeHandle, out: &mut String, seen: &mut HashSet<String>) {
    let t = ty.deref(ctx);
    if let Some(p) = t.downcast_ref::<PtrType>() {
        emit_typedefs(ctx, p.elem_type(), out, seen);
        return;
    }
    if let Some(a) = t.downcast_ref::<ArrayType>().cloned() {
        emit_typedefs(ctx, a.elem_type(), out, seen);
        let name = array_typedef_name(ctx, &a);
        if !seen.insert(name.clone()) {
            return;
        }
        writeln!(
            out,
            "typedef struct {{ {} e[{}]; }} {name};",
            c_type(ctx, a.elem_type()),
            a.len()
        )
        .unwrap();
        return;
    }
    if let Some(s) = t.downcast_ref::<StructType>().cloned() {
        for (_fname, fty) in s.fields() {
            emit_typedefs(ctx, fty, out, seen);
        }
        let name = s.name().to_string();
        if !seen.insert(name.clone()) {
            return;
        }
        write!(out, "typedef struct {{ ").unwrap();
        for (fname, fty) in s.fields() {
            write!(out, "{} {fname}; ", c_type(ctx, fty)).unwrap();
        }
        writeln!(out, "}} {name};").unwrap();
        return;
    }
    if let Some(u) = t.downcast_ref::<UnionType>().cloned() {
        for (_fname, fty) in u.fields() {
            emit_typedefs(ctx, fty, out, seen);
        }
        let name = u.name().to_string();
        if !seen.insert(name.clone()) {
            return;
        }
        write!(out, "typedef union {{ ").unwrap();
        for (fname, fty) in u.fields() {
            write!(out, "{} {fname}; ", c_type(ctx, fty)).unwrap();
        }
        writeln!(out, "}} {name};").unwrap();
    }
}

fn array_typedef_name(ctx: &Context, a: &ArrayType) -> String {
    format!("rc_arr_{}_{}", c_type_tag(ctx, a.elem_type()), a.len())
}

fn c_type_tag(ctx: &Context, ty: TypeHandle) -> String {
    c_type(ctx, ty)
        .replace('*', "p")
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect()
}

fn c_type(ctx: &Context, ty: TypeHandle) -> String {
    let t = ty.deref(ctx);
    if let Some(int_ty) = t.downcast_ref::<IntegerType>() {
        if int_ty.width() == 1 {
            return "bool".to_string();
        }
        let prefix = match int_ty.signedness() {
            Signedness::Unsigned => "uint",
            _ => "int",
        };
        return format!("{prefix}{}_t", int_ty.width());
    }
    if let Some(p) = t.downcast_ref::<PtrType>() {
        return format!("{} *", c_type(ctx, p.elem_type()));
    }
    if let Some(s) = t.downcast_ref::<StructType>() {
        return s.name().to_string();
    }
    if let Some(u) = t.downcast_ref::<UnionType>() {
        return u.name().to_string();
    }
    if let Some(a) = t.downcast_ref::<ArrayType>().cloned() {
        return array_typedef_name(ctx, &a);
    }
    if t.downcast_ref::<FP16Type>().is_some() {
        return "_Float16".to_string();
    }
    if t.downcast_ref::<FP32Type>().is_some() {
        return "float".to_string();
    }
    if t.downcast_ref::<FP64Type>().is_some() {
        return "double".to_string();
    }
    if t.downcast_ref::<F128Type>().is_some() {
        return "_Float128".to_string();
    }
    panic!("unsupported type in C codegen: {}", ty.disp(ctx));
}

fn float_byte_width(ctx: &Context, ty: TypeHandle) -> usize {
    let t = ty.deref(ctx);
    if t.downcast_ref::<FP16Type>().is_some() {
        2
    } else if t.downcast_ref::<FP32Type>().is_some() {
        4
    } else if t.downcast_ref::<FP64Type>().is_some() {
        8
    } else if t.downcast_ref::<F128Type>().is_some() {
        16
    } else {
        panic!("expected a float type, got {}", ty.disp(ctx));
    }
}

fn is_scalar_ty(ctx: &Context, ty: TypeHandle) -> bool {
    let t = ty.deref(ctx);
    t.downcast_ref::<IntegerType>().is_some()
        || t.downcast_ref::<PtrType>().is_some()
        || t.downcast_ref::<FP16Type>().is_some()
        || t.downcast_ref::<FP32Type>().is_some()
        || t.downcast_ref::<FP64Type>().is_some()
        || t.downcast_ref::<F128Type>().is_some()
}

fn pointee(ctx: &Context, ptr_val: Value) -> TypeHandle {
    let ty = ptr_val.get_type(ctx);
    ty.deref(ctx)
        .downcast_ref::<PtrType>()
        .unwrap_or_else(|| panic!("expected pointer type, got {}", ty.disp(ctx)))
        .elem_type()
}

/// Prototypes for direct calls whose bodies were not lowered (cross-crate items
/// without MIR, `extern "C"` functions, etc.).
fn extern_prototypes(ctx: &Context, func_ops: &[FuncOp], defined: &HashSet<String>) -> Vec<String> {
    let mut protos: HashMap<String, String> = HashMap::new();
    for f in func_ops {
        let region = OneRegionInterface::get_region(f, ctx);
        for b in region.deref(ctx).iter(ctx) {
            for op_ptr in b.deref(ctx).iter(ctx) {
                if let Some(op) = Operation::get_op::<CallOp>(op_ptr, ctx) {
                    let name =
                        Identifier::from((*op.get_attr_callee(ctx).unwrap()).clone()).to_string();
                    if defined.contains(&name) || protos.contains_key(&name) {
                        continue;
                    }
                    let opr = op.get_operation().deref(ctx);
                    let ret = c_type(ctx, opr.get_result(0).get_type(ctx));
                    let args: Vec<TypeHandle> = opr.operands().map(|v| v.get_type(ctx)).collect();
                    drop(opr);
                    protos.insert(name.clone(), c_prototype(&name, &ret, &args, ctx));
                } else if let Some(op) = Operation::get_op::<CallVoidOp>(op_ptr, ctx) {
                    let name = Identifier::from((*op.get_attr_void_callee(ctx).unwrap()).clone())
                        .to_string();
                    if defined.contains(&name) || protos.contains_key(&name) {
                        continue;
                    }
                    let opr = op.get_operation().deref(ctx);
                    let args: Vec<TypeHandle> = opr.operands().map(|v| v.get_type(ctx)).collect();
                    drop(opr);
                    protos.insert(name.clone(), c_prototype(&name, "void", &args, ctx));
                }
            }
        }
    }
    let mut out: Vec<String> = protos.into_values().collect();
    out.sort();
    out
}

fn c_prototype(name: &str, ret: &str, args: &[TypeHandle], ctx: &Context) -> String {
    let args_str = if args.is_empty() {
        "void".to_string()
    } else {
        args.iter()
            .enumerate()
            .map(|(i, ty)| format!("{} _p{i}", c_type(ctx, *ty)))
            .collect::<Vec<_>>()
            .join(", ")
    };
    format!("{ret} {name}({args_str})")
}

fn signature(ctx: &Context, f: &FuncOp) -> String {
    let name = f.get_symbol_name(ctx);
    let ty_handle = f.get_type(ctx);
    let ty_ref = ty_handle.deref(ctx);
    let func_ty = ty_ref
        .downcast_ref::<FunctionType>()
        .expect("FuncOp type is a FunctionType");
    let ret = func_ty.res_types();
    let ret_str = match ret.as_slice() {
        [] => "void".to_string(),
        [ty] => c_type(ctx, *ty),
        _ => unreachable!("rc dialect functions have at most one result"),
    };
    let args = func_ty.arg_types();
    let args_str = if args.is_empty() {
        "void".to_string()
    } else {
        args.iter()
            .enumerate()
            .map(|(i, ty)| format!("{} _p{i}", c_type(ctx, *ty)))
            .collect::<Vec<_>>()
            .join(", ")
    };
    format!("{ret_str} {name}({args_str})")
}

struct FnState {
    locals: HashMap<Value, (String, TypeHandle)>,
    temps: HashMap<Value, String>,
    blocks: HashMap<Ptr<BasicBlock>, usize>,
    next_temp: usize,
}

impl FnState {
    fn temp_for(&mut self, ctx: &Context, v: Value) -> String {
        if let Some(name) = self.temps.get(&v) {
            return name.clone();
        }
        let name = format!("_t{}", self.next_temp);
        self.next_temp += 1;
        self.temps.insert(v, name.clone());
        let _ = ctx;
        name
    }
}

fn emit_function(ctx: &Context, f: &FuncOp, out: &mut String) {
    writeln!(out, "{}", signature(ctx, f)).unwrap();
    out.push_str("{\n");

    let region = OneRegionInterface::get_region(f, ctx);
    let mut blocks = HashMap::new();
    for (idx, b) in region.deref(ctx).iter(ctx).enumerate() {
        blocks.insert(b, idx);
    }

    let mut state = FnState {
        locals: HashMap::new(),
        temps: HashMap::new(),
        blocks,
        next_temp: 0,
    };

    let entry = f.get_entry_block(ctx);
    for i in 0..entry.deref(ctx).get_num_arguments() {
        let v = entry.deref(ctx).get_argument(i);
        state.temps.insert(v, format!("_p{i}"));
    }

    let mut local_idx = 0usize;
    for b in region.deref(ctx).iter(ctx) {
        for op_ptr in b.deref(ctx).iter(ctx) {
            if let Some(alloca) = Operation::get_op::<AllocaOp>(op_ptr, ctx) {
                let result = alloca.get_result(ctx);
                let elem_ty = alloca.get_attr_elem_ty(ctx).unwrap().get_type(ctx);
                let name = format!("_l{local_idx}");
                local_idx += 1;
                writeln!(out, "    {} {name};", c_type(ctx, elem_ty)).unwrap();
                state.locals.insert(result, (name, elem_ty));
            }
        }
    }

    for (bb_idx, b) in region.deref(ctx).iter(ctx).enumerate() {
        writeln!(out, "bb{bb_idx}:;").unwrap();
        for op_ptr in b.deref(ctx).iter(ctx) {
            emit_op(ctx, op_ptr, &mut state, out);
        }
    }
    out.push_str("}\n");
}

fn ptr_expr(_ctx: &Context, state: &FnState, v: Value) -> String {
    if let Some((name, _)) = state.locals.get(&v) {
        return format!("&{name}");
    }
    state
        .temps
        .get(&v)
        .cloned()
        .unwrap_or_else(|| panic!("pointer value used before its defining op was emitted: {v:?}"))
}

fn emit_op(ctx: &Context, op_ptr: Ptr<Operation>, state: &mut FnState, out: &mut String) {
    if Operation::get_op::<AllocaOp>(op_ptr, ctx).is_some() {
        return;
    }
    if let Some(op) = Operation::get_op::<LoadOp>(op_ptr, ctx) {
        let slot = op.get_operand(ctx);
        let result = op.get_result(ctx);
        let ty = result.get_type(ctx);
        let t = state.temp_for(ctx, result);
        let p = ptr_expr(ctx, state, slot);
        writeln!(out, "    {} {t} = *({p});", c_type(ctx, ty)).unwrap();
        return;
    }
    if let Some(op) = Operation::get_op::<StoreOp>(op_ptr, ctx) {
        let opr = op.get_operation().deref(ctx);
        let slot = opr.get_operand(0);
        let value = opr.get_operand(1);
        drop(opr);
        let p = ptr_expr(ctx, state, slot);
        let value_expr = value_expr(ctx, state, value);
        writeln!(out, "    *({p}) = {value_expr};").unwrap();
        return;
    }
    if let Some(op) = Operation::get_op::<FieldPtrOp>(op_ptr, ctx) {
        let base = op.get_operand(ctx);
        let idx = op.field_index(ctx) as usize;
        let result = op.get_result(ctx);
        let base_pointee = pointee(ctx, base);
        let field = field_c_name(ctx, base_pointee, idx);
        let t = state.temp_for(ctx, result);
        let p = ptr_expr(ctx, state, base);
        writeln!(
            out,
            "    {} {t} = &({p})->{field};",
            c_type(ctx, result.get_type(ctx))
        )
        .unwrap();
        return;
    }
    if let Some(op) = Operation::get_op::<IdxPtrOp>(op_ptr, ctx) {
        let opr = op.get_operation().deref(ctx);
        let base = opr.get_operand(0);
        let index = opr.get_operand(1);
        drop(opr);
        let result = op.get_result(ctx);
        let t = state.temp_for(ctx, result);
        let p = ptr_expr(ctx, state, base);
        let i = value_expr(ctx, state, index);
        let base_pointee = pointee(ctx, base);
        let expr = if base_pointee
            .deref(ctx)
            .downcast_ref::<ArrayType>()
            .is_some()
        {
            format!("&({p})->e[{i}]")
        } else {
            format!("&({p})[{i}]")
        };
        writeln!(
            out,
            "    {} {t} = {expr};",
            c_type(ctx, result.get_type(ctx))
        )
        .unwrap();
        return;
    }
    if let Some(op) = Operation::get_op::<AggregateOp>(op_ptr, ctx) {
        let result = op.get_result(ctx);
        let ty = result.get_type(ctx);
        let opr = op.get_operation().deref(ctx);
        let fields: Vec<Value> = opr.operands().collect();
        drop(opr);
        let t = state.temp_for(ctx, result);
        if let Some(a) = ty.deref(ctx).downcast_ref::<ArrayType>().cloned() {
            let elems: Vec<String> = fields
                .into_iter()
                .map(|v| value_expr(ctx, state, v))
                .collect();
            writeln!(
                out,
                "    {} {t} = {{ .e = {{ {} }} }};",
                c_type(ctx, ty),
                elems.join(", ")
            )
            .unwrap();
            let _ = a;
            return;
        }
        let inits: Vec<String> = fields
            .into_iter()
            .map(|v| value_expr(ctx, state, v))
            .collect();
        writeln!(
            out,
            "    {} {t} = {{ {} }};",
            c_type(ctx, ty),
            inits.join(", ")
        )
        .unwrap();
        return;
    }
    if let Some(op) = Operation::get_op::<ExtractOp>(op_ptr, ctx) {
        let base = op.get_operand(ctx);
        let idx = op.field_index(ctx) as usize;
        let result = op.get_result(ctx);
        let base_ty = base.get_type(ctx);
        let field = field_c_name(ctx, base_ty, idx);
        let t = state.temp_for(ctx, result);
        let e = value_expr(ctx, state, base);
        writeln!(
            out,
            "    {} {t} = ({e}).{field};",
            c_type(ctx, result.get_type(ctx))
        )
        .unwrap();
        return;
    }
    if let Some(op) = Operation::get_op::<ConstOp>(op_ptr, ctx) {
        let attr = op.get_attr_value(ctx).unwrap();
        let result = op.get_result(ctx);
        let ty: TypeHandle = attr.get_type().into();
        let t = state.temp_for(ctx, result);
        writeln!(
            out,
            "    {} {t} = {}u;",
            c_type(ctx, ty),
            attr.value().to_string_decimal(false)
        )
        .unwrap();
        return;
    }
    if let Some(op) = Operation::get_op::<FloatConstOp>(op_ptr, ctx) {
        let bits = op.get_attr_bits(ctx).unwrap();
        let result = op.get_result(ctx);
        let ty = result.get_type(ctx);
        let t = state.temp_for(ctx, result);
        let cty = c_type(ctx, ty);
        let nbytes = float_byte_width(ctx, ty);
        let raw = bits.value().to_u128();
        let bytes = raw.to_le_bytes();
        let arr = format!("_fb{}", state.next_temp);
        state.next_temp += 1;
        let inits = bytes[..nbytes]
            .iter()
            .map(|b| b.to_string())
            .collect::<Vec<_>>()
            .join(", ");
        writeln!(out, "    const uint8_t {arr}[{nbytes}] = {{ {inits} }};").unwrap();
        writeln!(out, "    {cty} {t};").unwrap();
        writeln!(out, "    memcpy(&{t}, {arr}, sizeof({t}));").unwrap();
        return;
    }
    if let Some(op) = Operation::get_op::<FnAddrOp>(op_ptr, ctx) {
        let name = op.get_attr_fn_sym(ctx).unwrap();
        let result = op.get_result(ctx);
        let t = state.temp_for(ctx, result);
        writeln!(
            out,
            "    {} {t} = ({})&{};",
            c_type(ctx, result.get_type(ctx)),
            c_type(ctx, result.get_type(ctx)),
            name.disp(ctx)
        )
        .unwrap();
        return;
    }
    if let Some(op) = Operation::get_op::<StrConstOp>(op_ptr, ctx) {
        let bytes: Vec<u8> = op.get_attr_bytes(ctx).unwrap().as_ref().clone();
        let result = op.get_result(ctx);
        let ty = result.get_type(ctx);
        let t = state.temp_for(ctx, result);
        let arr = format!("_sb{}", state.next_temp);
        state.next_temp += 1;
        let inits = if bytes.is_empty() {
            "0".to_string()
        } else {
            bytes
                .iter()
                .map(|b| b.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        };
        writeln!(out, "    static const uint8_t {arr}[] = {{ {inits} }};").unwrap();
        if let Some(p) = ty.deref(ctx).downcast_ref::<PtrType>() {
            let elem = p.elem_type();
            if elem.deref(ctx).downcast_ref::<StructType>().is_some() {
                let fat = format!("_sf{}", state.next_temp);
                state.next_temp += 1;
                let fat_ty = c_type(ctx, elem);
                writeln!(
                    out,
                    "    static {fat_ty} {fat} = {{ (uint8_t*){arr}, {} }};",
                    bytes.len()
                )
                .unwrap();
                writeln!(out, "    {} {t} = &{fat};", c_type(ctx, ty)).unwrap();
            } else {
                writeln!(
                    out,
                    "    {} {t} = ({}){arr};",
                    c_type(ctx, ty),
                    c_type(ctx, ty)
                )
                .unwrap();
            }
        } else {
            let is_fat = ty.deref(ctx).downcast_ref::<StructType>().is_some_and(|s| {
                s.field_name(0).map(|n| n.to_string()) == Some("ptr".into())
                    && s.field_name(1).map(|n| n.to_string()) == Some("len".into())
            });
            if is_fat {
                writeln!(
                    out,
                    "    {} {t} = {{ (uint8_t*){arr}, {} }};",
                    c_type(ctx, ty),
                    bytes.len()
                )
                .unwrap();
            } else {
                writeln!(out, "    {} {t};", c_type(ctx, ty)).unwrap();
                writeln!(
                    out,
                    "    memcpy(&{t}, {arr}, sizeof({t}) < sizeof({arr}) ? sizeof({t}) : sizeof({arr}));"
                )
                .unwrap();
            }
        }
        return;
    }
    if let Some(op) = Operation::get_op::<BinOp>(op_ptr, ctx) {
        let opr = op.get_operation().deref(ctx);
        let lhs = opr.get_operand(0);
        let rhs = opr.get_operand(1);
        let result_ty = opr.get_result(0).get_type(ctx);
        drop(opr);
        let kind = op.kind(ctx);
        let lhs_e = value_expr(ctx, state, lhs);
        let rhs_e = value_expr(ctx, state, rhs);
        let result = op.get_result(ctx);
        let t = state.temp_for(ctx, result);
        writeln!(
            out,
            "    {} {t} = {lhs_e} {} {rhs_e};",
            c_type(ctx, result_ty),
            c_binop(kind)
        )
        .unwrap();
        return;
    }
    if let Some(op) = Operation::get_op::<CheckedBinOp>(op_ptr, ctx) {
        let opr = op.get_operation().deref(ctx);
        let lhs = opr.get_operand(0);
        let rhs = opr.get_operand(1);
        let result_ty = opr.get_result(0).get_type(ctx);
        drop(opr);
        let kind = op.kind(ctx);
        let lhs_e = value_expr(ctx, state, lhs);
        let rhs_e = value_expr(ctx, state, rhs);
        let result = op.get_result(ctx);
        let t = state.temp_for(ctx, result);
        let s = result_ty
            .deref(ctx)
            .downcast_ref::<StructType>()
            .cloned()
            .expect("checked binop yields (T, bool)");
        let val_ty = s.field_ty(0).expect("tuple field 0");
        let val_cty = c_type(ctx, val_ty);
        let vtmp = format!("_ov{}", state.next_temp);
        state.next_temp += 1;
        match kind {
            BinOpKind::Add | BinOpKind::Sub | BinOpKind::Mul => {
                let builtin = match kind {
                    BinOpKind::Add => "__builtin_add_overflow",
                    BinOpKind::Sub => "__builtin_sub_overflow",
                    BinOpKind::Mul => "__builtin_mul_overflow",
                    _ => unreachable!(),
                };
                writeln!(out, "    {val_cty} {vtmp};").unwrap();
                writeln!(
                    out,
                    "    bool {vtmp}_o = {builtin}({lhs_e}, {rhs_e}, &{vtmp});"
                )
                .unwrap();
                writeln!(
                    out,
                    "    {} {t} = {{ {vtmp}, {vtmp}_o }};",
                    c_type(ctx, result_ty)
                )
                .unwrap();
            }
            BinOpKind::Div | BinOpKind::Rem => {
                let min = signed_min_expr(&val_cty);
                writeln!(
                    out,
                    "    {} {t} = {{ ({val_cty})({lhs_e} {} {rhs_e}), ({rhs_e} == 0) || ({lhs_e} == {min} && {rhs_e} == -1) }};",
                    c_type(ctx, result_ty),
                    c_binop(kind)
                )
                .unwrap();
            }
            BinOpKind::Shl | BinOpKind::Shr => {
                let width = val_ty
                    .deref(ctx)
                    .downcast_ref::<IntegerType>()
                    .map(|i| i.width())
                    .unwrap_or(32);
                writeln!(
                    out,
                    "    {} {t} = {{ ({val_cty})({lhs_e} {} {rhs_e}), ({rhs_e} >= {width}) }};",
                    c_type(ctx, result_ty),
                    c_binop(kind)
                )
                .unwrap();
            }
            _ => {
                writeln!(
                    out,
                    "    {} {t} = {{ {lhs_e} {} {rhs_e}, false }};",
                    c_type(ctx, result_ty),
                    c_binop(kind)
                )
                .unwrap();
            }
        }
        return;
    }
    if let Some(op) = Operation::get_op::<NotOp>(op_ptr, ctx) {
        let operand = op.get_operand(ctx);
        let result_ty = op.get_operation().deref(ctx).get_result(0).get_type(ctx);
        let e = value_expr(ctx, state, operand);
        let result = op.get_result(ctx);
        let t = state.temp_for(ctx, result);
        let is_bool = c_type(ctx, result_ty) == "bool";
        writeln!(
            out,
            "    {} {t} = {}{e};",
            c_type(ctx, result_ty),
            if is_bool { "!" } else { "~" }
        )
        .unwrap();
        return;
    }
    if let Some(op) = Operation::get_op::<NegOp>(op_ptr, ctx) {
        let operand = op.get_operand(ctx);
        let result_ty = op.get_operation().deref(ctx).get_result(0).get_type(ctx);
        let e = value_expr(ctx, state, operand);
        let result = op.get_result(ctx);
        let t = state.temp_for(ctx, result);
        writeln!(out, "    {} {t} = -{e};", c_type(ctx, result_ty)).unwrap();
        return;
    }
    if let Some(op) = Operation::get_op::<CastOp>(op_ptr, ctx) {
        let operand = op.get_operand(ctx);
        let result_ty = op.get_operation().deref(ctx).get_result(0).get_type(ctx);
        let src_ty = operand.get_type(ctx);
        let e = value_expr(ctx, state, operand);
        let result = op.get_result(ctx);
        let t = state.temp_for(ctx, result);
        let cty = c_type(ctx, result_ty);
        if is_scalar_ty(ctx, result_ty) && is_scalar_ty(ctx, src_ty) {
            writeln!(out, "    {cty} {t} = ({cty}){e};").unwrap();
        } else {
            writeln!(out, "    {cty} {t};").unwrap();
            writeln!(out, "    {{ __typeof__({e}) _src = ({e}); memcpy(&{t}, &_src, sizeof({t}) < sizeof(_src) ? sizeof({t}) : sizeof(_src)); }}").unwrap();
        }
        return;
    }
    if let Some(op) = Operation::get_op::<CallOp>(op_ptr, ctx) {
        let callee = op.get_attr_callee(ctx).unwrap();
        let opr = op.get_operation().deref(ctx);
        let args: Vec<Value> = opr.operands().collect();
        let result_ty = opr.get_result(0).get_type(ctx);
        drop(opr);
        let args_e: Vec<String> = args
            .into_iter()
            .map(|v| value_expr(ctx, state, v))
            .collect();
        let result = op.get_result(ctx);
        let t = state.temp_for(ctx, result);
        writeln!(
            out,
            "    {} {t} = {}({});",
            c_type(ctx, result_ty),
            callee.disp(ctx),
            args_e.join(", ")
        )
        .unwrap();
        return;
    }
    if let Some(op) = Operation::get_op::<CallVoidOp>(op_ptr, ctx) {
        let callee = op.get_attr_void_callee(ctx).unwrap();
        let opr = op.get_operation().deref(ctx);
        let args: Vec<Value> = opr.operands().collect();
        drop(opr);
        let args_e: Vec<String> = args
            .into_iter()
            .map(|v| value_expr(ctx, state, v))
            .collect();
        writeln!(out, "    {}({});", callee.disp(ctx), args_e.join(", ")).unwrap();
        return;
    }
    if let Some(op) = Operation::get_op::<ICallOp>(op_ptr, ctx) {
        let slot = op.slot_index(ctx);
        let opr = op.get_operation().deref(ctx);
        let mut ops: Vec<Value> = opr.operands().collect();
        let result_ty = opr.get_result(0).get_type(ctx);
        drop(opr);
        let vtable = ops.remove(0);
        let arg_tys: Vec<String> = ops.iter().map(|v| c_type(ctx, v.get_type(ctx))).collect();
        let args_e: Vec<String> = ops.into_iter().map(|v| value_expr(ctx, state, v)).collect();
        let vt_e = value_expr(ctx, state, vtable);
        let result = op.get_result(ctx);
        let t = state.temp_for(ctx, result);
        let ret = c_type(ctx, result_ty);
        writeln!(
            out,
            "    {ret} {t} = (({ret}(*)({}))((void**)({vt_e}))[{slot}])({});",
            arg_tys.join(", "),
            args_e.join(", ")
        )
        .unwrap();
        return;
    }
    if let Some(op) = Operation::get_op::<ICallVoidOp>(op_ptr, ctx) {
        let slot = op.slot_index(ctx);
        let opr = op.get_operation().deref(ctx);
        let mut ops: Vec<Value> = opr.operands().collect();
        drop(opr);
        let vtable = ops.remove(0);
        let arg_tys: Vec<String> = ops.iter().map(|v| c_type(ctx, v.get_type(ctx))).collect();
        let args_e: Vec<String> = ops.into_iter().map(|v| value_expr(ctx, state, v)).collect();
        let vt_e = value_expr(ctx, state, vtable);
        writeln!(
            out,
            "    ((void(*)({}))((void**)({vt_e}))[{slot}])({});",
            arg_tys.join(", "),
            args_e.join(", ")
        )
        .unwrap();
        return;
    }
    if let Some(op) = Operation::get_op::<BranchOp>(op_ptr, ctx) {
        let dest = state.blocks[&op.dest(ctx)];
        writeln!(out, "    goto bb{dest};").unwrap();
        return;
    }
    if let Some(op) = Operation::get_op::<CondBranchOp>(op_ptr, ctx) {
        let cond = op.get_operand(ctx);
        let cond_e = value_expr(ctx, state, cond);
        let then_dest = state.blocks[&op.then_dest(ctx)];
        let else_dest = state.blocks[&op.else_dest(ctx)];
        writeln!(
            out,
            "    if ({cond_e}) {{ goto bb{then_dest}; }} else {{ goto bb{else_dest}; }}"
        )
        .unwrap();
        return;
    }
    if let Some(op) = Operation::get_op::<AssertOp>(op_ptr, ctx) {
        let cond = op.get_operand(ctx);
        let cond_e = value_expr(ctx, state, cond);
        let expected = op.expected(ctx);
        let dest = state.blocks[&op.dest(ctx)];
        let expected_c = if expected { "true" } else { "false" };
        writeln!(
            out,
            "    if (({cond_e}) != {expected_c}) {{ abort(); }} goto bb{dest};"
        )
        .unwrap();
        return;
    }
    if let Some(op) = Operation::get_op::<SwitchOp>(op_ptr, ctx) {
        let discr = op.get_operand(ctx);
        let discr_e = value_expr(ctx, state, discr);
        let cases = op.cases(ctx);
        let opr = op.get_operation().deref(ctx);
        let n_succs = opr.get_num_successors();
        let successors: Vec<Ptr<BasicBlock>> = (0..n_succs).map(|i| opr.get_successor(i)).collect();
        drop(opr);
        writeln!(out, "    switch ({discr_e}) {{").unwrap();
        for (case, succ) in cases.iter().zip(successors.iter()) {
            let dest = state.blocks[succ];
            writeln!(
                out,
                "    case {}: goto bb{dest};",
                case.value().to_string_decimal(false)
            )
            .unwrap();
        }
        let otherwise = state.blocks[successors.last().unwrap()];
        writeln!(out, "    default: goto bb{otherwise};").unwrap();
        out.push_str("    }\n");
        return;
    }
    if let Some(op) = Operation::get_op::<ReturnOp>(op_ptr, ctx) {
        match op.get_operand_opt(ctx) {
            Some(v) => {
                let e = value_expr(ctx, state, v);
                writeln!(out, "    return {e};").unwrap();
            }
            None => {
                out.push_str("    return;\n");
            }
        }
        return;
    }
    if let Some(op) = Operation::get_op::<AsmOp>(op_ptr, ctx) {
        emit_asm(ctx, state, &op, out);
        return;
    }
    if Operation::get_op::<UnreachableOp>(op_ptr, ctx).is_some() {
        out.push_str(
            "#ifdef __GNUC__\n    __builtin_unreachable();\n#else\n    abort();\n#endif\n",
        );
        return;
    }
    unreachable!("codegen: unhandled rc-dialect op");
}

fn c_escape(s: &str) -> String {
    let mut out = String::new();
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            '\r' => out.push_str("\\r"),
            _ => out.push(c),
        }
    }
    out
}

fn emit_asm(ctx: &Context, state: &mut FnState, op: &AsmOp, out: &mut String) {
    let tmpl = op.template(ctx);
    let cons = op.constraints(ctx);
    let clob = op.clobbers(ctx);
    let n_outs = op.n_outs(ctx) as usize;
    let opr = op.get_operation().deref(ctx);
    let operands: Vec<Value> = opr.operands().collect();
    drop(opr);
    let cons_list: Vec<&str> = if cons.is_empty() {
        Vec::new()
    } else {
        cons.split('|').collect()
    };
    writeln!(out, "    {{").unwrap();
    let mut out_temps = Vec::new();
    for i in 0..n_outs {
        let addr = operands[i];
        let elem = pointee(ctx, addr);
        let t = format!("_ao{}", state.next_temp);
        state.next_temp += 1;
        let cty = c_type(ctx, elem);
        let (base, reg) = split_reg(cons_list.get(i).copied().unwrap_or("=r"));
        let plus = base.contains('+');
        if let Some(reg) = reg {
            writeln!(out, "        register {cty} {t} __asm__(\"{reg}\");").unwrap();
        } else {
            writeln!(out, "        {cty} {t};").unwrap();
        }
        if plus {
            let p = ptr_expr(ctx, state, addr);
            writeln!(out, "        {t} = *({p});").unwrap();
        }
        out_temps.push((t, base.replace('@', ""), addr));
    }
    let mut in_temps = Vec::new();
    for (j, val) in operands.iter().skip(n_outs).enumerate() {
        let cons_i = cons_list.get(n_outs + j).copied().unwrap_or("r");
        let (base, reg) = split_reg(cons_i);
        let e = value_expr(ctx, state, *val);
        let cty = c_type(ctx, val.get_type(ctx));
        let t = format!("_ai{}", state.next_temp);
        state.next_temp += 1;
        if let Some(reg) = reg {
            writeln!(out, "        register {cty} {t} __asm__(\"{reg}\");").unwrap();
            writeln!(out, "        {t} = {e};").unwrap();
            in_temps.push((t, "r".to_string()));
        } else {
            writeln!(out, "        {cty} {t} = {e};").unwrap();
            in_temps.push((t, base.to_string()));
        }
    }
    writeln!(out, "        __asm__ __volatile__(\"{}\"", c_escape(&tmpl)).unwrap();
    let outs_e: Vec<String> = out_temps
        .iter()
        .map(|(t, c, _)| format!("\"{c}\"({t})"))
        .collect();
    let ins_e: Vec<String> = in_temps
        .iter()
        .map(|(t, c)| format!("\"{c}\"({t})"))
        .collect();
    let clobs: Vec<String> = if clob.is_empty() {
        Vec::new()
    } else {
        clob.split('|')
            .filter(|s| !s.is_empty())
            .map(|s| format!("\"{}\"", c_escape(s)))
            .collect()
    };
    writeln!(out, "            : {}", outs_e.join(", ")).unwrap();
    writeln!(out, "            : {}", ins_e.join(", ")).unwrap();
    writeln!(out, "            : {}", clobs.join(", ")).unwrap();
    out.push_str("        );\n");
    for (t, _, addr) in &out_temps {
        let p = ptr_expr(ctx, state, *addr);
        writeln!(out, "        *({p}) = {t};").unwrap();
    }
    out.push_str("    }\n");
    if let Some(dest) = op.dest(ctx) {
        let d = state.blocks[&dest];
        writeln!(out, "    goto bb{d};").unwrap();
    } else {
        out.push_str(
            "#ifdef __GNUC__\n    __builtin_unreachable();\n#else\n    abort();\n#endif\n",
        );
    }
}

fn split_reg(c: &str) -> (&str, Option<&str>) {
    match c.split_once('@') {
        Some((a, b)) => (a, Some(b)),
        None => (c, None),
    }
}

fn field_c_name(ctx: &Context, struct_ty: TypeHandle, idx: usize) -> String {
    if let Some(s) = struct_ty.deref(ctx).downcast_ref::<StructType>() {
        return s
            .field_name(idx)
            .map(|n| n.to_string())
            .unwrap_or_else(|| format!("_{idx}"));
    }
    if let Some(u) = struct_ty.deref(ctx).downcast_ref::<UnionType>() {
        return u
            .field_name(idx)
            .map(|n| n.to_string())
            .unwrap_or_else(|| format!("_{idx}"));
    }
    if struct_ty.deref(ctx).downcast_ref::<ArrayType>().is_some() {
        return "e".into();
    }
    format!("_{idx}")
}

fn signed_min_expr(cty: &str) -> String {
    match cty {
        "int8_t" => "INT8_MIN".into(),
        "int16_t" => "INT16_MIN".into(),
        "int32_t" => "INT32_MIN".into(),
        "int64_t" => "INT64_MIN".into(),
        _ => "0".into(),
    }
}

fn value_expr(_ctx: &Context, state: &FnState, v: Value) -> String {
    if let Some((name, _)) = state.locals.get(&v) {
        return format!("&{name}");
    }
    state
        .temps
        .get(&v)
        .cloned()
        .unwrap_or_else(|| panic!("value used before its defining op was emitted: {v:?}"))
}

fn c_binop(kind: BinOpKind) -> &'static str {
    match kind {
        BinOpKind::Add => "+",
        BinOpKind::Sub => "-",
        BinOpKind::Mul => "*",
        BinOpKind::Div => "/",
        BinOpKind::Rem => "%",
        BinOpKind::BitXor => "^",
        BinOpKind::BitAnd => "&",
        BinOpKind::BitOr => "|",
        BinOpKind::Shl => "<<",
        BinOpKind::Shr => ">>",
        BinOpKind::Eq => "==",
        BinOpKind::Lt => "<",
        BinOpKind::Le => "<=",
        BinOpKind::Ne => "!=",
        BinOpKind::Ge => ">=",
        BinOpKind::Gt => ">",
    }
}
