//! The `rc` dialect: a CFG-shaped IR mirroring rustc's MIR basic-block/terminator
//! structure 1:1, used as the intermediate representation between MIR and emitted C.
//!
//! Every MIR `Local` becomes a stack slot via [`AllocaOp`]; every MIR `BasicBlock`
//! becomes one pliron [`pliron::basic_block::BasicBlock`] terminated by exactly one
//! of [`BranchOp`], [`CondBranchOp`], [`SwitchOp`], [`ReturnOp`], or [`UnreachableOp`].

use pliron::{
    basic_block::BasicBlock,
    builtin::attributes::{BoolAttr, BytesAttr, IdentifierAttr, IntegerAttr, TypeAttr, VecAttr},
    context::{Context, Ptr},
    derive::{pliron_attr, pliron_op, pliron_type},
    identifier::Identifier,
    op::Op,
    operation::Operation,
    r#type::{Type, TypeHandle, TypedHandle},
    value::Value,
};

/// A pointer to a value of `elem_type`. Used for stack slots ([`AllocaOp`]),
/// Rust references / raw pointers, and the result of [`FieldPtrOp`]/[`IdxPtrOp`].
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

/// A C-like product type: a named Rust struct or a tuple (fields `_0`, `_1`, …).
/// Also used for fat pointers (`ptr` + `len`) and as the wrapper around arrays.
#[pliron_type(
    name = "rc.struct",
    format = "$name ` {` vec($field_names, CharSpace(`,`)) ` : ` vec($field_tys, CharSpace(`,`)) `}`",
    verifier = "succ"
)]
#[derive(Hash, PartialEq, Eq, Debug, Clone)]
pub struct StructType {
    name: Identifier,
    field_names: Vec<Identifier>,
    field_tys: Vec<TypeHandle>,
}

impl StructType {
    pub fn get(
        ctx: &Context,
        name: Identifier,
        fields: Vec<(Identifier, TypeHandle)>,
    ) -> TypedHandle<Self> {
        let (field_names, field_tys): (Vec<_>, Vec<_>) = fields.into_iter().unzip();
        Self::instantiate(
            StructType {
                name,
                field_names,
                field_tys,
            },
            ctx,
        )
    }

    pub fn name(&self) -> &Identifier {
        &self.name
    }

    pub fn fields(&self) -> impl Iterator<Item = (&Identifier, TypeHandle)> {
        self.field_names.iter().zip(self.field_tys.iter().copied())
    }

    pub fn field_ty(&self, index: usize) -> Option<TypeHandle> {
        self.field_tys.get(index).copied()
    }

    pub fn field_name(&self, index: usize) -> Option<&Identifier> {
        self.field_names.get(index)
    }
}

/// A C union, used as the payload of a tagged Rust enum.
#[pliron_type(
    name = "rc.union",
    format = "$name ` {` vec($field_names, CharSpace(`,`)) ` : ` vec($field_tys, CharSpace(`,`)) `}`",
    verifier = "succ"
)]
#[derive(Hash, PartialEq, Eq, Debug, Clone)]
pub struct UnionType {
    name: Identifier,
    field_names: Vec<Identifier>,
    field_tys: Vec<TypeHandle>,
}

impl UnionType {
    pub fn get(
        ctx: &Context,
        name: Identifier,
        fields: Vec<(Identifier, TypeHandle)>,
    ) -> TypedHandle<Self> {
        let (field_names, field_tys): (Vec<_>, Vec<_>) = fields.into_iter().unzip();
        Self::instantiate(
            UnionType {
                name,
                field_names,
                field_tys,
            },
            ctx,
        )
    }

    pub fn name(&self) -> &Identifier {
        &self.name
    }

    pub fn fields(&self) -> impl Iterator<Item = (&Identifier, TypeHandle)> {
        self.field_names.iter().zip(self.field_tys.iter().copied())
    }

    pub fn field_ty(&self, index: usize) -> Option<TypeHandle> {
        self.field_tys.get(index).copied()
    }

    pub fn field_name(&self, index: usize) -> Option<&Identifier> {
        self.field_names.get(index)
    }
}

/// IEEE binary128 (`f128`), emitted as C `_Float128`.
#[pliron_type(
    name = "rc.f128",
    format = "`f128`",
    generate_get = true,
    verifier = "succ"
)]
#[derive(Hash, PartialEq, Eq, Debug, Clone)]
pub struct F128Type;

/// A fixed-length array `[T; N]`, emitted as a C struct wrapping `T e[N]` so
/// the value can be assigned and passed by value.
#[pliron_type(
    name = "rc.array",
    generate_get = true,
    format = "`[` $len ` x ` $elem `]`",
    verifier = "succ"
)]
#[derive(Hash, PartialEq, Eq, Debug, Clone)]
pub struct ArrayType {
    elem: TypeHandle,
    len: u64,
}

impl ArrayType {
    pub fn elem_type(&self) -> TypeHandle {
        self.elem
    }

    pub fn len(&self) -> u64 {
        self.len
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

/// Pointer to field `field` of the struct (or array wrapper) pointed to by `$0`.
#[pliron_op(
    name = "rc.fieldptr",
    format = "$0 `[` attr($field, $IntegerAttr) `]` ` : ` type($0)",
    interfaces = [pliron::builtin::op_interfaces::OneOpdInterface, pliron::builtin::op_interfaces::OneResultInterface],
    attributes = (field: IntegerAttr),
    verifier = "succ",
)]
pub struct FieldPtrOp;

impl FieldPtrOp {
    pub fn new(ctx: &mut Context, base: Value, field: u32, result_ty: TypeHandle) -> Self {
        let idx_ty = pliron::builtin::types::IntegerType::get(
            ctx,
            32,
            pliron::builtin::types::Signedness::Unsigned,
        );
        let field_attr = IntegerAttr::new(
            idx_ty,
            pliron::utils::apint::APInt::from_u128(field as u128, pliron::utils::apint::bw(32)),
        );
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![result_ty],
            vec![base],
            vec![],
            0,
        );
        let op = FieldPtrOp { op };
        op.set_attr_field(ctx, field_attr);
        op
    }

    pub fn field_index(&self, ctx: &Context) -> u32 {
        self.get_attr_field(ctx)
            .expect("rc.fieldptr must carry a field attribute")
            .value()
            .to_u64() as u32
    }
}

/// Pointer to element `$1` of the array/slice pointed to by `$0`.
#[pliron_op(
    name = "rc.idxptr",
    format = "$0 `[` $1 `]` ` : ` type($0)",
    interfaces = [pliron::builtin::op_interfaces::NOpdsInterface<2>, pliron::builtin::op_interfaces::OneResultInterface],
    verifier = "succ",
)]
pub struct IdxPtrOp;

impl IdxPtrOp {
    pub fn new(ctx: &mut Context, base: Value, index: Value, result_ty: TypeHandle) -> Self {
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![result_ty],
            vec![base, index],
            vec![],
            0,
        );
        IdxPtrOp { op }
    }
}

/// Builds a struct/tuple/array/fat-pointer value from its fields (in order).
#[pliron_op(
    name = "rc.aggregate",
    format = "`{` operands(CharSpace(`,`)) `}` ` : ` type($0)",
    interfaces = [pliron::builtin::op_interfaces::OneResultInterface],
    verifier = "succ",
)]
pub struct AggregateOp;

impl AggregateOp {
    pub fn new(ctx: &mut Context, fields: Vec<Value>, result_ty: TypeHandle) -> Self {
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![result_ty],
            fields,
            vec![],
            0,
        );
        AggregateOp { op }
    }
}

/// A `&str` / `&[u8]` literal: pointer + length over a private static byte array.
#[pliron_op(
    name = "rc.strconst",
    format = "attr($bytes, $BytesAttr) ` : ` type($0)",
    interfaces = [pliron::builtin::op_interfaces::NOpdsInterface<0>, pliron::builtin::op_interfaces::OneResultInterface],
    attributes = (bytes: BytesAttr),
    verifier = "succ",
)]
pub struct StrConstOp;

impl StrConstOp {
    pub fn new(ctx: &mut Context, bytes: Vec<u8>, result_ty: TypeHandle) -> Self {
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![result_ty],
            vec![],
            vec![],
            0,
        );
        let op = StrConstOp { op };
        op.set_attr_bytes(ctx, BytesAttr::new(bytes));
        op
    }
}

/// Extracts field `field` from a struct/tuple/fat-pointer value.
#[pliron_op(
    name = "rc.extract",
    format = "$0 `[` attr($extract_field, $IntegerAttr) `]` ` : ` type($0)",
    interfaces = [pliron::builtin::op_interfaces::OneOpdInterface, pliron::builtin::op_interfaces::OneResultInterface],
    attributes = (extract_field: IntegerAttr),
    verifier = "succ",
)]
pub struct ExtractOp;

impl ExtractOp {
    pub fn new(ctx: &mut Context, value: Value, field: u32, result_ty: TypeHandle) -> Self {
        let idx_ty = pliron::builtin::types::IntegerType::get(
            ctx,
            32,
            pliron::builtin::types::Signedness::Unsigned,
        );
        let field_attr = IntegerAttr::new(
            idx_ty,
            pliron::utils::apint::APInt::from_u128(field as u128, pliron::utils::apint::bw(32)),
        );
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![result_ty],
            vec![value],
            vec![],
            0,
        );
        let op = ExtractOp { op };
        op.set_attr_extract_field(ctx, field_attr);
        op
    }

    pub fn field_index(&self, ctx: &Context) -> u32 {
        self.get_attr_extract_field(ctx)
            .expect("rc.extract must carry a field attribute")
            .value()
            .to_u64() as u32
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

/// Overflow-checked arithmetic yielding a `(T, bool)` struct: wrapping result + overflow flag.
#[pliron_op(
    name = "rc.checked_binop",
    format = "$0 ` `attr($checked_kind, $BinOpKind) ` ` $1 ` : ` type($0)",
    interfaces = [pliron::builtin::op_interfaces::NOpdsInterface<2>, pliron::builtin::op_interfaces::OneResultInterface],
    attributes = (checked_kind: BinOpKind),
    verifier = "succ",
)]
pub struct CheckedBinOp;

impl CheckedBinOp {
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
        let op = CheckedBinOp { op };
        op.set_attr_checked_kind(ctx, kind);
        op
    }

    pub fn kind(&self, ctx: &Context) -> BinOpKind {
        *self
            .get_attr_checked_kind(ctx)
            .expect("rc.checked_binop must carry a kind attribute")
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

/// A direct call to a `()`-returning (C `void`) function.
#[pliron_op(
    name = "rc.callvoid",
    format = "`@`attr($void_callee, $IdentifierAttr) `(` operands(CharSpace(`,`)) `)`",
    interfaces = [pliron::builtin::op_interfaces::NResultsInterface<0>],
    attributes = (void_callee: IdentifierAttr),
    verifier = "succ",
)]
pub struct CallVoidOp;

impl CallVoidOp {
    pub fn new(ctx: &mut Context, callee: IdentifierAttr, args: Vec<Value>) -> Self {
        let op = Operation::new(ctx, Self::get_concrete_op_info(), vec![], args, vec![], 0);
        let op = CallVoidOp { op };
        op.set_attr_void_callee(ctx, callee);
        op
    }
}

/// Address of a function symbol, used to populate vtables.
#[pliron_op(
    name = "rc.fnaddr",
    format = "`@`attr($fn_sym, $IdentifierAttr) ` : ` type($0)",
    interfaces = [pliron::builtin::op_interfaces::NOpdsInterface<0>, pliron::builtin::op_interfaces::OneResultInterface],
    attributes = (fn_sym: IdentifierAttr),
    verifier = "succ",
)]
pub struct FnAddrOp;

impl FnAddrOp {
    pub fn new(ctx: &mut Context, name: IdentifierAttr, result_ty: TypeHandle) -> Self {
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![result_ty],
            vec![],
            vec![],
            0,
        );
        let op = FnAddrOp { op };
        op.set_attr_fn_sym(ctx, name);
        op
    }
}

/// Indirect call through a vtable slot: `((ret(*)(args))((void**)vtable)[slot])(args…)`.
#[pliron_op(
    name = "rc.icall",
    format = "`[` attr($slot, $IntegerAttr) `]` `(` operands(CharSpace(`,`)) `)` ` : ` type($0)",
    interfaces = [pliron::builtin::op_interfaces::OneResultInterface],
    attributes = (slot: IntegerAttr),
    verifier = "succ",
)]
pub struct ICallOp;

impl ICallOp {
    pub fn new(
        ctx: &mut Context,
        vtable: Value,
        slot: u32,
        args: Vec<Value>,
        result_ty: TypeHandle,
    ) -> Self {
        let mut operands = vec![vtable];
        operands.extend(args);
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![result_ty],
            operands,
            vec![],
            0,
        );
        let op = ICallOp { op };
        let idx_ty = pliron::builtin::types::IntegerType::get(
            ctx,
            32,
            pliron::builtin::types::Signedness::Unsigned,
        );
        let slot_attr = IntegerAttr::new(
            idx_ty,
            pliron::utils::apint::APInt::from_u128(slot as u128, pliron::utils::apint::bw(32)),
        );
        op.set_attr_slot(ctx, slot_attr);
        op
    }

    pub fn slot_index(&self, ctx: &Context) -> u32 {
        self.get_attr_slot(ctx)
            .expect("rc.icall must carry a slot attribute")
            .value()
            .to_u64() as u32
    }
}

/// Void-returning indirect vtable call.
#[pliron_op(
    name = "rc.icallvoid",
    format = "`[` attr($void_slot, $IntegerAttr) `]` `(` operands(CharSpace(`,`)) `)`",
    interfaces = [pliron::builtin::op_interfaces::NResultsInterface<0>],
    attributes = (void_slot: IntegerAttr),
    verifier = "succ",
)]
pub struct ICallVoidOp;

impl ICallVoidOp {
    pub fn new(ctx: &mut Context, vtable: Value, slot: u32, args: Vec<Value>) -> Self {
        let mut operands = vec![vtable];
        operands.extend(args);
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![],
            operands,
            vec![],
            0,
        );
        let op = ICallVoidOp { op };
        let idx_ty = pliron::builtin::types::IntegerType::get(
            ctx,
            32,
            pliron::builtin::types::Signedness::Unsigned,
        );
        let slot_attr = IntegerAttr::new(
            idx_ty,
            pliron::utils::apint::APInt::from_u128(slot as u128, pliron::utils::apint::bw(32)),
        );
        op.set_attr_void_slot(ctx, slot_attr);
        op
    }

    pub fn slot_index(&self, ctx: &Context) -> u32 {
        self.get_attr_void_slot(ctx)
            .expect("rc.icallvoid must carry a slot attribute")
            .value()
            .to_u64() as u32
    }
}

/// A floating-point literal, stored as IEEE bits.
#[pliron_op(
    name = "rc.fconst",
    format = "attr($bits, $IntegerAttr) ` : ` type($0)",
    interfaces = [pliron::builtin::op_interfaces::NOpdsInterface<0>, pliron::builtin::op_interfaces::OneResultInterface],
    attributes = (bits: IntegerAttr),
    verifier = "succ",
)]
pub struct FloatConstOp;

impl FloatConstOp {
    pub fn new(ctx: &mut Context, bits: IntegerAttr, result_ty: TypeHandle) -> Self {
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![result_ty],
            vec![],
            vec![],
            0,
        );
        let op = FloatConstOp { op };
        op.set_attr_bits(ctx, bits);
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

/// Runtime assertion (`TerminatorKind::Assert`): continue to the successor if
/// `cond == expected`, otherwise abort.
#[pliron_op(
    name = "rc.assert",
    format = "$0 ` expected ` attr($expected, $BoolAttr)",
    interfaces = [
        pliron::builtin::op_interfaces::IsTerminatorInterface,
        pliron::builtin::op_interfaces::OneOpdInterface,
        pliron::builtin::op_interfaces::NResultsInterface<0>
    ],
    attributes = (expected: BoolAttr),
    verifier = "succ",
)]
pub struct AssertOp;

impl AssertOp {
    pub fn new(ctx: &mut Context, cond: Value, expected: bool, dest: Ptr<BasicBlock>) -> Self {
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![],
            vec![cond],
            vec![dest],
            0,
        );
        let op = AssertOp { op };
        op.set_attr_expected(ctx, BoolAttr::new(expected));
        op
    }

    pub fn expected(&self, ctx: &Context) -> bool {
        self.get_attr_expected(ctx)
            .expect("rc.assert must carry an expected attribute")
            .clone()
            .into()
    }

    pub fn dest(&self, ctx: &Context) -> Ptr<BasicBlock> {
        self.get_operation().deref(ctx).get_successor(0)
    }
}

/// GNU C extended `asm`, recovered from a MIR `InlineAsm` terminator.
///
/// Operands are `n_outs` store addresses followed by input values. Constraints
/// are `|`-separated, outputs first.
#[pliron_op(
    name = "rc.asm",
    format = "attr($asm_tmpl, $BytesAttr)",
    interfaces = [
        pliron::builtin::op_interfaces::IsTerminatorInterface,
        pliron::builtin::op_interfaces::NResultsInterface<0>
    ],
    attributes = (asm_tmpl: BytesAttr, asm_cons: BytesAttr, asm_clob: BytesAttr, asm_nouts: IntegerAttr),
    verifier = "succ",
)]
pub struct AsmOp;

impl AsmOp {
    pub fn new(
        ctx: &mut Context,
        operands: Vec<Value>,
        dest: Option<Ptr<BasicBlock>>,
        template: Vec<u8>,
        constraints: Vec<u8>,
        clobbers: Vec<u8>,
        n_outs: u32,
    ) -> Self {
        let succs = dest.into_iter().collect();
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![],
            operands,
            succs,
            0,
        );
        let op = AsmOp { op };
        op.set_attr_asm_tmpl(ctx, BytesAttr::new(template));
        op.set_attr_asm_cons(ctx, BytesAttr::new(constraints));
        op.set_attr_asm_clob(ctx, BytesAttr::new(clobbers));
        let idx_ty = pliron::builtin::types::IntegerType::get(
            ctx,
            32,
            pliron::builtin::types::Signedness::Unsigned,
        );
        op.set_attr_asm_nouts(
            ctx,
            IntegerAttr::new(
                idx_ty,
                pliron::utils::apint::APInt::from_u128(
                    n_outs as u128,
                    pliron::utils::apint::bw(32),
                ),
            ),
        );
        op
    }

    pub fn template(&self, ctx: &Context) -> String {
        String::from_utf8_lossy(self.get_attr_asm_tmpl(ctx).unwrap().as_ref()).into_owned()
    }

    pub fn constraints(&self, ctx: &Context) -> String {
        String::from_utf8_lossy(self.get_attr_asm_cons(ctx).unwrap().as_ref()).into_owned()
    }

    pub fn clobbers(&self, ctx: &Context) -> String {
        String::from_utf8_lossy(self.get_attr_asm_clob(ctx).unwrap().as_ref()).into_owned()
    }

    pub fn n_outs(&self, ctx: &Context) -> u32 {
        self.get_attr_asm_nouts(ctx)
            .expect("rc.asm must carry asm_nouts")
            .value()
            .to_u64() as u32
    }

    pub fn dest(&self, ctx: &Context) -> Option<Ptr<BasicBlock>> {
        let opr = self.get_operation().deref(ctx);
        if opr.get_num_successors() == 0 {
            None
        } else {
            Some(opr.get_successor(0))
        }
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
