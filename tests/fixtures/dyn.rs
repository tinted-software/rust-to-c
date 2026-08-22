trait T {
    fn f(&self) -> i32;
}

struct S;

impl T for S {
    fn f(&self) -> i32 {
        42
    }
}

fn go(x: &dyn T) -> i32 {
    x.f()
}

pub fn compute() -> i32 {
    go(&S)
}
