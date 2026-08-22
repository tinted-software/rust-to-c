fn bump(acc: &mut i32) {
    *acc += 1;
}

pub fn compute() -> i32 {
    let mut n = 0;
    bump(&mut n);
    bump(&mut n);
    n
}
