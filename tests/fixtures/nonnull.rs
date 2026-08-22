use std::ptr::NonNull;

pub fn compute() -> i32 {
    let x = 7i32;
    let p = NonNull::from(&x);
    unsafe { *p.as_ptr() }
}
