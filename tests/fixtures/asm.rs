pub fn compute() -> i32 {
    let mut n = 3i32;
    unsafe {
        core::arch::asm!(
            "addl $1, {0}",
            inout(reg) n,
            options(att_syntax, nomem, nostack, preserves_flags)
        );
    }
    n
}
