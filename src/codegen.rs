//! Emits ANSI-ish C source (uses `<stdint.h>`/`<stdbool.h>`/`<stdlib.h>` and, when
//! available, GCC's `__builtin_unreachable`) from a module of `rc`-dialect [`FuncOp`]s.

use crate::dialect::{
    AllocaOp, BinOp, BinOpKind, BranchOp, CallOp, CastOp, CondBranchOp, ConstOp, LoadOp, NegOp,
    NotOp, ReturnOp, StoreOp, SwitchOp, UnreachableOp,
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
        types::{FunctionType, IntegerType, Signedness},
    },
    context::{Context, Ptr},
    linked_list::ContainsLinkedList,
    op::Op,
    operation::Operation,
    printable::Printable,
    r#type::{TypeHandle, Typed},
    value::Value,
};
use std::collections::HashMap;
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
    out.push_str("#include <stdint.h>\n#include <stdbool.h>\n#include <stdlib.h>\n\n");

    for f in &func_ops {
        writeln!(out, "{};", signature(ctx, f)).unwrap();
    }
    out.push('\n');

    for f in &func_ops {
        emit_function(ctx, f, &mut out);
        out.push('\n');
    }
    out
}

fn c_type(ctx: &Context, ty: TypeHandle) -> String {
    let int_ty = ty
        .deref(ctx)
        .downcast_ref::<IntegerType>()
        .expect("rc dialect only produces IntegerType-valued C values")
        .clone();
    if int_ty.width() == 1 {
        return "bool".to_string();
    }
    let prefix = match int_ty.signedness() {
        Signedness::Unsigned => "uint",
        _ => "int",
    };
    format!("{prefix}{}_t", int_ty.width())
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

    // First pass: declare every local (rc.alloca result) up front, C89-style.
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

    // Second pass: emit each block as a goto-labelled section.
    for (bb_idx, b) in region.deref(ctx).iter(ctx).enumerate() {
        writeln!(out, "bb{bb_idx}:;").unwrap();
        for op_ptr in b.deref(ctx).iter(ctx) {
            emit_op(ctx, op_ptr, &mut state, out);
        }
    }
    out.push_str("}\n");
}

fn emit_op(ctx: &Context, op_ptr: Ptr<Operation>, state: &mut FnState, out: &mut String) {
    if Operation::get_op::<AllocaOp>(op_ptr, ctx).is_some() {
        return; // declared up front
    }
    if let Some(op) = Operation::get_op::<LoadOp>(op_ptr, ctx) {
        let slot = op.get_operand(ctx);
        let result = op.get_result(ctx);
        let (slot_name, ty) = state.locals[&slot].clone();
        let t = state.temp_for(ctx, result);
        writeln!(out, "    {} {t} = {slot_name};", c_type(ctx, ty)).unwrap();
        return;
    }
    if let Some(op) = Operation::get_op::<StoreOp>(op_ptr, ctx) {
        let opr = op.get_operation().deref(ctx);
        let slot = opr.get_operand(0);
        let value = opr.get_operand(1);
        drop(opr);
        let (slot_name, _) = state.locals[&slot].clone();
        let value_expr = value_expr(ctx, state, value);
        writeln!(out, "    {slot_name} = {value_expr};").unwrap();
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
        let e = value_expr(ctx, state, operand);
        let result = op.get_result(ctx);
        let t = state.temp_for(ctx, result);
        let cty = c_type(ctx, result_ty);
        writeln!(out, "    {cty} {t} = ({cty}){e};").unwrap();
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
    if Operation::get_op::<UnreachableOp>(op_ptr, ctx).is_some() {
        out.push_str(
            "#ifdef __GNUC__\n    __builtin_unreachable();\n#else\n    abort();\n#endif\n",
        );
        return;
    }
    unreachable!("codegen: unhandled rc-dialect op");
}

fn value_expr(_ctx: &Context, state: &FnState, v: Value) -> String {
    if let Some((name, _)) = state.locals.get(&v) {
        return name.clone();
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
