//! The `rc` dialect: a CFG-shaped IR mirroring rustc's MIR basic-block/terminator
//! structure 1:1, used as the intermediate representation between MIR and emitted C.
//!
//! Every MIR `Local` becomes a stack slot via [`AllocaOp`]; every MIR `BasicBlock`
//! becomes one pliron [`pliron::basic_block::BasicBlock`] terminated by exactly one
//! of [`BranchOp`], [`CondBranchOp`], [`SwitchOp`], [`ReturnOp`], or [`UnreachableOp`].

use pliron::{
    basic_block::BasicBlock,
    builtin::attributes::{IdentifierAttr, IntegerAttr, TypeAttr, VecAttr},
    context::{Context, Ptr},
    derive::{pliron_attr, pliron_op, pliron_type},
    op::Op,
    operation::Operation,
    r#type::{Type, TypeHandle, TypedHandle},
    value::Value,
};

/// A pointer to a stack slot holding a value of `elem_type`. Used only as the
/// result type of [`AllocaOp`] and the operand type of [`LoadOp`]/[`StoreOp`];
/// the `rc` dialect never models heap pointers, references, or raw-pointer casts.
#[pliron_type(name = "rc.ptr", format = "`*` $0", verifier = "succ")]
#[derive(Hash, PartialEq, Eq, Debug, Clone)]
pub struct PtrType(TypeHandle);

impl PtrType {
    pub fn get(ctx: &Context, elem_type: TypeHandle) -> TypedHandle<Self> {
        Self::instantiate(PtrType(elem_type), ctx)
    }

    pub fn elem_type(&self) -> TypeHandle {
        self.0
    }
}

/// Allocates one function-local stack slot. Backs every MIR `Local`; the
/// resulting pointer is only ever consumed by [`LoadOp`]/[`StoreOp`] on this
/// function's own slots, never escaped or aliased.
#[pliron_op(
    name = "rc.alloca",
    format = "attr($elem_ty, $TypeAttr) ` : ` type($0)",
    interfaces = [pliron::builtin::op_interfaces::NOpdsInterface<0>, pliron::builtin::op_interfaces::OneResultInterface],
    attributes = (elem_ty: TypeAttr),
    verifier = "succ",
)]
pub struct AllocaOp;

impl AllocaOp {
    pub fn new(ctx: &mut Context, elem_ty: TypeHandle) -> Self {
        let ptr_ty: TypeHandle = PtrType::get(ctx, elem_ty).into();
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![ptr_ty],
            vec![],
            vec![],
            0,
        );
        let op = AllocaOp { op };
        op.set_attr_elem_ty(ctx, TypeAttr::new(elem_ty));
        op
    }
}

/// Reads the current value out of a stack slot.
#[pliron_op(
    name = "rc.load",
    format = "$0",
    interfaces = [pliron::builtin::op_interfaces::OneOpdInterface, pliron::builtin::op_interfaces::OneResultInterface],
    verifier = "succ",
)]
pub struct LoadOp;

impl LoadOp {
    pub fn new(ctx: &mut Context, slot: Value, result_ty: TypeHandle) -> Self {
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![result_ty],
            vec![slot],
            vec![],
            0,
        );
        LoadOp { op }
    }
}

/// Writes a value into a stack slot.
#[pliron_op(
    name = "rc.store",
    format = "`*` $0 ` <- ` $1",
    interfaces = [pliron::builtin::op_interfaces::NOpdsInterface<2>, pliron::builtin::op_interfaces::NResultsInterface<0>],
    verifier = "succ",
)]
pub struct StoreOp;

impl StoreOp {
    pub fn new(ctx: &mut Context, slot: Value, value: Value) -> Self {
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![],
            vec![slot, value],
            vec![],
            0,
        );
        StoreOp { op }
    }
}

/// A fixed-width integer or bool literal.
#[pliron_op(
    name = "rc.const",
    format = "attr($value, $IntegerAttr) ` : ` type($0)",
    interfaces = [pliron::builtin::op_interfaces::NOpdsInterface<0>, pliron::builtin::op_interfaces::OneResultInterface],
    attributes = (value: IntegerAttr),
    verifier = "succ",
)]
pub struct ConstOp;

impl ConstOp {
    pub fn new(ctx: &mut Context, value: IntegerAttr) -> Self {
        let ty: TypeHandle = value.get_type().into();
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![ty],
            vec![],
            vec![],
            0,
        );
        let op = ConstOp { op };
        op.set_attr_value(ctx, value);
        op
    }
}

/// A direct rename of `rustc_public::mir::BinOp`'s checked-arithmetic-free subset.
#[pliron_attr(name = "rc.binop_kind", format, verifier = "succ")]
#[derive(PartialEq, Eq, Clone, Copy, Debug, Hash)]
pub enum BinOpKind {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    BitXor,
    BitAnd,
    BitOr,
    Shl,
    Shr,
    Eq,
    Lt,
    Le,
    Ne,
    Ge,
    Gt,
}

/// A binary arithmetic/comparison/bitwise operation.
#[pliron_op(
    name = "rc.binop",
    format = "$0 ` `attr($kind, $BinOpKind) ` ` $1 ` : ` type($0)",
    interfaces = [pliron::builtin::op_interfaces::NOpdsInterface<2>, pliron::builtin::op_interfaces::OneResultInterface],
    attributes = (kind: BinOpKind),
    verifier = "succ",
)]
pub struct BinOp;

impl BinOp {
    pub fn new(
        ctx: &mut Context,
        kind: BinOpKind,
        result_ty: TypeHandle,
        lhs: Value,
        rhs: Value,
    ) -> Self {
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![result_ty],
            vec![lhs, rhs],
            vec![],
            0,
        );
        let op = BinOp { op };
        op.set_attr_kind(ctx, kind);
        op
    }

    pub fn kind(&self, ctx: &Context) -> BinOpKind {
        *self
            .get_attr_kind(ctx)
            .expect("rc.binop must carry a kind attribute")
    }
}

/// Boolean/bitwise negation (`rustc_public::mir::UnOp::Not`).
#[pliron_op(
    name = "rc.not",
    format = "$0 ` : ` type($0)",
    interfaces = [pliron::builtin::op_interfaces::OneOpdInterface, pliron::builtin::op_interfaces::OneResultInterface],
    verifier = "succ",
)]
pub struct NotOp;

impl NotOp {
    pub fn new(ctx: &mut Context, result_ty: TypeHandle, operand: Value) -> Self {
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![result_ty],
            vec![operand],
            vec![],
            0,
        );
        NotOp { op }
    }
}

/// Arithmetic negation (`rustc_public::mir::UnOp::Neg`).
#[pliron_op(
    name = "rc.neg",
    format = "$0 ` : ` type($0)",
    interfaces = [pliron::builtin::op_interfaces::OneOpdInterface, pliron::builtin::op_interfaces::OneResultInterface],
    verifier = "succ",
)]
pub struct NegOp;

impl NegOp {
    pub fn new(ctx: &mut Context, result_ty: TypeHandle, operand: Value) -> Self {
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![result_ty],
            vec![operand],
            vec![],
            0,
        );
        NegOp { op }
    }
}

/// Integer-to-integer width/signedness cast (`rustc_public::mir::CastKind::IntToInt`),
/// e.g. `x as i64` or `flag as i32`. The target type is the op's result type.
#[pliron_op(
    name = "rc.cast",
    format = "$0 ` : ` type($0)",
    interfaces = [pliron::builtin::op_interfaces::OneOpdInterface, pliron::builtin::op_interfaces::OneResultInterface],
    verifier = "succ",
)]
pub struct CastOp;

impl CastOp {
    pub fn new(ctx: &mut Context, result_ty: TypeHandle, operand: Value) -> Self {
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![result_ty],
            vec![operand],
            vec![],
            0,
        );
        CastOp { op }
    }
}

/// A direct (non-generic, non-trait, non-indirect) function call, `callee(args...) -> result`.
#[pliron_op(
    name = "rc.call",
    format = "`@`attr($callee, $IdentifierAttr) `(` operands(CharSpace(`,`)) `)` ` : ` type($0)",
    interfaces = [pliron::builtin::op_interfaces::OneResultInterface],
    attributes = (callee: IdentifierAttr),
    verifier = "succ",
)]
pub struct CallOp;

impl CallOp {
    pub fn new(
        ctx: &mut Context,
        callee: IdentifierAttr,
        args: Vec<Value>,
        result_ty: TypeHandle,
    ) -> Self {
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![result_ty],
            args,
            vec![],
            0,
        );
        let op = CallOp { op };
        op.set_attr_callee(ctx, callee);
        op
    }
}

/// Unconditional branch to one successor block.
#[pliron_op(
    name = "rc.br",
    format = "succ($0)",
    interfaces = [
        pliron::builtin::op_interfaces::IsTerminatorInterface,
        pliron::builtin::op_interfaces::NOpdsInterface<0>,
        pliron::builtin::op_interfaces::NResultsInterface<0>
    ],
    verifier = "succ",
)]
pub struct BranchOp;

impl BranchOp {
    pub fn new(ctx: &mut Context, dest: Ptr<BasicBlock>) -> Self {
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![],
            vec![],
            vec![dest],
            0,
        );
        BranchOp { op }
    }

    pub fn dest(&self, ctx: &Context) -> Ptr<BasicBlock> {
        self.get_operation().deref(ctx).get_successor(0)
    }
}

/// Two-way branch on a 1-bit condition.
#[pliron_op(
    name = "rc.condbr",
    format = "$0 ` ? ` succ($0) ` : ` succ($1)",
    interfaces = [
        pliron::builtin::op_interfaces::IsTerminatorInterface,
        pliron::builtin::op_interfaces::OneOpdInterface,
        pliron::builtin::op_interfaces::NResultsInterface<0>
    ],
    verifier = "succ",
)]
pub struct CondBranchOp;

impl CondBranchOp {
    pub fn new(
        ctx: &mut Context,
        cond: Value,
        then_dest: Ptr<BasicBlock>,
        else_dest: Ptr<BasicBlock>,
    ) -> Self {
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![],
            vec![cond],
            vec![then_dest, else_dest],
            0,
        );
        CondBranchOp { op }
    }

    pub fn then_dest(&self, ctx: &Context) -> Ptr<BasicBlock> {
        self.get_operation().deref(ctx).get_successor(0)
    }

    pub fn else_dest(&self, ctx: &Context) -> Ptr<BasicBlock> {
        self.get_operation().deref(ctx).get_successor(1)
    }
}

/// N-way branch on an integer discriminant. Successors are `[case_0, .., case_{n-1}, otherwise]`,
/// with `cases[i]` naming the discriminant value for successor `i`; the last successor
/// (with no entry in `cases`) is the `otherwise` (default) target.
#[pliron_op(
    name = "rc.switch",
    format = "$0",
    interfaces = [
        pliron::builtin::op_interfaces::IsTerminatorInterface,
        pliron::builtin::op_interfaces::OneOpdInterface,
        pliron::builtin::op_interfaces::NResultsInterface<0>
    ],
    attributes = (cases: VecAttr),
    verifier = "succ",
)]
pub struct SwitchOp;

impl SwitchOp {
    pub fn new(
        ctx: &mut Context,
        discr: Value,
        cases: Vec<IntegerAttr>,
        dests: Vec<Ptr<BasicBlock>>,
    ) -> Self {
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![],
            vec![discr],
            dests,
            0,
        );
        let op = SwitchOp { op };
        op.set_attr_cases(
            ctx,
            VecAttr::new(cases.into_iter().map(|c| c.into()).collect()),
        );
        op
    }

    /// The discriminant values for successors `0..successors.len() - 1`; the final
    /// successor is the `otherwise` (default) target and has no corresponding entry.
    pub fn cases(&self, ctx: &Context) -> Vec<IntegerAttr> {
        self.get_attr_cases(ctx)
            .expect("rc.switch must carry a cases attribute")
            .0
            .iter()
            .map(|a| {
                a.downcast_ref::<IntegerAttr>()
                    .expect("rc.switch cases must be IntegerAttr")
                    .clone()
            })
            .collect()
    }
}

/// Returns from the enclosing function, carrying local 0's final value (or no
/// operand for a `void`-returning function).
#[pliron_op(
    name = "rc.return",
    format = "operands(CharSpace(`,`))",
    interfaces = [
        pliron::builtin::op_interfaces::IsTerminatorInterface,
        pliron::builtin::op_interfaces::NResultsInterface<0>,
        pliron::builtin::op_interfaces::OptionalOpdInterface
    ],
    verifier = "succ",
)]
pub struct ReturnOp;

impl ReturnOp {
    pub fn new(ctx: &mut Context, value: Option<Value>) -> Self {
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![],
            value.into_iter().collect(),
            vec![],
            0,
        );
        ReturnOp { op }
    }
}

/// Marks unreachable code (diverging calls, `TerminatorKind::Unreachable`).
#[pliron_op(
    name = "rc.unreachable",
    format = "``",
    interfaces = [
        pliron::builtin::op_interfaces::IsTerminatorInterface,
        pliron::builtin::op_interfaces::NOpdsInterface<0>,
        pliron::builtin::op_interfaces::NResultsInterface<0>
    ],
    verifier = "succ",
)]
pub struct UnreachableOp;

impl UnreachableOp {
    pub fn new(ctx: &mut Context) -> Self {
        let op = Operation::new(ctx, Self::get_concrete_op_info(), vec![], vec![], vec![], 0);
        UnreachableOp { op }
    }
}
