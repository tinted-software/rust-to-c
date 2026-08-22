fn add1(x: &i32) -> i32 {
    *x + 1
}

fn sum2(xs: &[i32]) -> i32 {
    xs[0] + xs[1]
}

pub fn compute() -> i32 {
    let v = 10;
    let a = [3i32, 7];
    add1(&v) + sum2(&a)
}
