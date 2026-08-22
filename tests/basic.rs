//! End-to-end integration tests: run the translator on fixture Rust sources,
//! compile the emitted C with the system C compiler, execute the result, and
//! assert on observable behavior (the process exit code).

use std::path::{Path, PathBuf};
use std::process::Command;

/// Runs the translator binary on `fixture`, returning its (status, stdout, stderr).
fn translate(fixture: &str, out_dir: &Path) -> (std::process::ExitStatus, String, String) {
    translate_with(fixture, out_dir, &["-C", "overflow-checks=off"])
}

fn translate_with(
    fixture: &str,
    out_dir: &Path,
    extra: &[&str],
) -> (std::process::ExitStatus, String, String) {
    let sysroot = String::from_utf8(
        Command::new("rustc")
            .args(["+nightly", "--print", "sysroot"])
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| o.stdout)
            .unwrap_or_else(|| {
                Command::new("rustc")
                    .args(["--print", "sysroot"])
                    .output()
                    .expect("rustc must be available")
                    .stdout
            }),
    )
    .expect("sysroot is valid utf8")
    .trim()
    .to_string();

    let fixture_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(fixture);

    let mut cmd = Command::new(env!("CARGO_BIN_EXE_rust-to-c"));
    cmd.args(["--crate-type", "lib"]);
    cmd.args(extra);
    cmd.arg("-o")
        .arg(out_dir.join(fixture.replace(".rs", ".c")))
        .arg(&fixture_path)
        .env("LD_LIBRARY_PATH", format!("{sysroot}/lib"));
    let output = cmd.output().expect("failed to run translator");

    (
        output.status,
        String::from_utf8_lossy(&output.stdout).into_owned(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

/// Picks whichever of `cc`, `gcc`, `clang` is available, preferring `cc`.
fn c_compiler() -> &'static str {
    for candidate in ["cc", "gcc", "clang"] {
        if Command::new(candidate).arg("--version").output().is_ok() {
            return candidate;
        }
    }
    panic!("no C compiler (cc/gcc/clang) found on PATH");
}

/// Translates `fixture`, compiles the result with a tiny C harness that calls
/// `compute()` (mangled per rustc's v0 scheme) from `main`, runs it, and
/// returns the process exit code.
fn run_fixture(fixture: &str) -> i32 {
    run_fixture_with(fixture, &["-C", "overflow-checks=off"]).unwrap()
}

fn run_fixture_with(fixture: &str, extra: &[&str]) -> Option<i32> {
    run_fixture_with_harness(fixture, extra, "")
}

fn run_fixture_with_harness(fixture: &str, extra: &[&str], harness_extra: &str) -> Option<i32> {
    let dir = tempdir();
    let (status, _stdout, stderr) = translate_with(fixture, &dir, extra);
    assert!(
        status.success(),
        "translator failed for {fixture}: {stderr}"
    );

    let c_path = dir.join(fixture.replace(".rs", ".c"));
    let c_source = std::fs::read_to_string(&c_path).expect("translator must produce a .c file");
    let mangled = c_source
        .lines()
        .find_map(|l| {
            let l = l.trim();
            l.strip_prefix("int32_t ")
                .and_then(|rest| rest.strip_suffix("(void);"))
        })
        .unwrap_or_else(|| panic!("could not find `compute` declaration in:\n{c_source}"));

    let harness_path = dir.join("harness.c");
    std::fs::write(
        &harness_path,
        format!(
            "{harness_extra}extern int {mangled}(void);\nint main(void) {{ return {mangled}(); }}\n"
        ),
    )
    .unwrap();

    let bin_path = dir.join("a.out");
    let compile = Command::new(c_compiler())
        .arg(&c_path)
        .arg(&harness_path)
        .arg("-o")
        .arg(&bin_path)
        .output()
        .expect("failed to run C compiler");
    assert!(
        compile.status.success(),
        "C compilation failed for {fixture}: {}\nC source:\n{c_source}",
        String::from_utf8_lossy(&compile.stderr)
    );

    let run = Command::new(&bin_path)
        .output()
        .expect("failed to run compiled binary");
    run.status.code()
}

fn tempdir() -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "rust-to-c-test-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn arith_computes_expected_value() {
    // `2 + 3 * 4 == 14`
    assert_eq!(run_fixture("arith.rs"), 14);
}

#[test]
fn branch_computes_expected_value() {
    // `sum(1..=10) == 55`, then the `if sum > 0` branch returns it unchanged.
    assert_eq!(run_fixture("branch.rs"), 55);
}

#[test]
fn call_computes_expected_value() {
    // `double(double(5)) + 1 == 21`
    assert_eq!(run_fixture("call.rs"), 21);
}

#[test]
fn cast_computes_expected_value() {
    // `(1000i64 as i32 as u8 & 0xFF) as i32 + (1000 > 500) as i32 == 232 + 1 == 233`
    assert_eq!(run_fixture("cast.rs"), 233);
}

#[test]
fn unsupported_construct_is_rejected_with_diagnostic() {
    let dir = tempdir();
    let (status, _stdout, stderr) = translate("unsupported.rs", &dir);
    assert!(
        !status.success(),
        "translator should reject closures, but it succeeded"
    );
    assert!(
        stderr.contains("not yet supported"),
        "expected a \"not yet supported\" diagnostic, got:\n{stderr}"
    );
    assert!(
        stderr.contains("unsupported.rs"),
        "expected the diagnostic to name the source file, got:\n{stderr}"
    );
}

#[test]
fn aggregates_compute_expected_value() {
    // Point { 3, 4 } via a tuple: 3 + 4 == 7
    assert_eq!(run_fixture("aggregates.rs"), 7);
}

#[test]
fn arrays_compute_expected_value() {
    // [1, 2, 3] summed == 6
    assert_eq!(run_fixture("arrays.rs"), 6);
}

#[test]
fn refs_and_slices_compute_expected_value() {
    // add1(&10) + sum2(&[3, 7]) == 11 + 10 == 21
    assert_eq!(run_fixture("refs.rs"), 21);
}

#[test]
fn overflow_checked_add_without_overflow() {
    assert_eq!(
        run_fixture_with("overflow.rs", &["-C", "overflow-checks=on"]).unwrap(),
        3
    );
}

#[test]
fn overflow_checked_add_aborts_on_overflow() {
    assert!(
        run_fixture_with("overflow_abort.rs", &["-C", "overflow-checks=on"]).is_none(),
        "overflow should abort (exit via signal)"
    );
}

#[test]
fn void_calls_and_mut_refs() {
    // bump(&mut n) twice: 0 -> 2
    assert_eq!(run_fixture("unit.rs"), 2);
}

#[test]
fn floats_cast_to_i32() {
    // (1.5f32 as f64 * 2.0) as i32 == 3
    assert_eq!(run_fixture("floats.rs"), 3);
}

#[test]
fn f128_cast_to_i32() {
    assert_eq!(run_fixture("f128.rs"), 7);
}

#[test]
fn fieldless_enum_match() {
    // Lane::Right = 4 matches 20
    assert_eq!(run_fixture("enums.rs"), 20);
}

#[test]
fn enum_with_fields_match() {
    // E::C(3, 4) => 7
    assert_eq!(run_fixture("enum_data.rs"), 7);
}

#[test]
fn char_as_i32() {
    assert_eq!(run_fixture("char.rs"), 65);
}

#[test]
fn nonnull_pattern_type() {
    assert_eq!(run_fixture("nonnull.rs"), 7);
}

#[test]
fn str_literal_len() {
    assert_eq!(run_fixture("str.rs"), 2);
}

#[test]
fn extern_c_call_is_prototyped() {
    let extra =
        "#include <stdint.h>\nint32_t rust_to_c_add(int32_t a, int32_t b) { return a + b; }\n";
    assert_eq!(
        run_fixture_with_harness("extern_c.rs", &["-C", "overflow-checks=off"], extra).unwrap(),
        7
    );
}

#[test]
fn byte_array_literal() {
    assert_eq!(run_fixture("byte_array.rs"), 97 + 98);
}

#[test]
fn nested_str_ref_const() {
    assert_eq!(run_fixture("str_ref.rs"), 2);
}

#[test]
fn int_ref_literal() {
    assert_eq!(run_fixture("intref.rs"), 7);
}

#[test]
fn diverging_call_in_dead_branch() {
    assert_eq!(run_fixture("diverge.rs"), 4);
}

#[test]
fn never_return_in_dead_branch() {
    assert_eq!(run_fixture("never.rs"), 5);
}

#[test]
fn dyn_trait_virtual_call() {
    assert_eq!(run_fixture("dyn.rs"), 42);
}

#[test]
fn inline_asm_add_immediate() {
    assert_eq!(run_fixture("asm.rs"), 4);
}
