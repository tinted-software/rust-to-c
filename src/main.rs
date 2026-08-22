//! rustc MIR -> C translator: the first working slice of a crustc-inspired
//! bootstrap-oriented Rust-to-C transpiler.

#![feature(rustc_private)]

extern crate rustc_driver;
extern crate rustc_interface;
extern crate rustc_middle;
extern crate rustc_public;
extern crate rustc_public_bridge;

mod asm;
mod codegen;
mod diagnostics;
mod dialect;
mod lower;

use diagnostics::Diagnostics;
use pliron::builtin::op_interfaces::SingleBlockRegionInterface;
use pliron::builtin::ops::ModuleOp;
use pliron::context::Context;
use pliron::op::Op;
use rustc_public::CompilerError;
use rustc_public::ItemKind;
use rustc_public::mir::mono::{Instance, InstanceKind};
use rustc_public::run;
use std::collections::HashSet;
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};

static HAD_ERRORS: AtomicBool = AtomicBool::new(false);

fn main() -> ExitCode {
    let rustc_args: Vec<String> = std::env::args().collect();
    let result = run!(&rustc_args, translate);
    let had_errors = HAD_ERRORS.load(Ordering::SeqCst);
    match result {
        Ok(_) | Err(CompilerError::Skipped | CompilerError::Interrupted(_)) if !had_errors => {
            ExitCode::SUCCESS
        }
        _ => ExitCode::FAILURE,
    }
}

fn translate() -> ControlFlow<()> {
    // Cargo build scripts must actually run on the host. Lowering them to C is
    // not required for `-Zbuild-std`; let rustc's LLVM backend produce the
    // `build_script_build` binary.
    if is_host_build_script() {
        return ControlFlow::Continue(());
    }

    let crate_name = rustc_public::local_crate().name;
    let mut ctx = Context::new();
    let module = ModuleOp::new(
        &mut ctx,
        crate_name.as_str().try_into().expect("valid module name"),
    );

    let mut diags = Diagnostics::default();
    let mut visited: HashSet<String> = HashSet::new();
    let mut worklist: Vec<Instance> = Vec::new();

    if let Some(entry_fn) = rustc_public::entry_fn() {
        if let Ok(instance) = Instance::try_from(entry_fn) {
            worklist.push(instance);
        }
    } else {
        // Library crate (`core`/`alloc`/`std`, `--crate-type lib`): translate
        // every monomorphic local function with a body.
        for item in rustc_public::all_local_items() {
            if item.kind() != ItemKind::Fn
                || item.is_foreign_item()
                || item.requires_monomorphization()
                || !item.has_body()
            {
                continue;
            }
            if let Ok(instance) = Instance::try_from(item) {
                worklist.push(instance);
            }
        }
    }

    while let Some(instance) = worklist.pop() {
        if matches!(
            instance.kind,
            InstanceKind::Virtual { .. } | InstanceKind::LlvmIntrinsic
        ) {
            continue;
        }
        let mangled = instance.mangled_name();
        if !visited.insert(mangled) {
            continue;
        }
        if !instance.has_body() {
            continue;
        }
        if let Some(lowered) = lower::lower_function(&mut ctx, instance, &mut diags) {
            module.append_operation(&mut ctx, lowered.func_op.get_operation(), 0);
            for callee in lowered.callees {
                worklist.push(callee);
            }
        }
    }

    if !diags.is_empty() {
        if let Some(report) = diags.into_report() {
            eprintln!("{report}");
        }
        HAD_ERRORS.store(true, Ordering::SeqCst);
        return ControlFlow::Break(());
    }

    let out_path = output_path(&crate_name);
    let c_source = codegen::emit_module(&ctx, module);
    if let Err(e) = std::fs::write(&out_path, c_source) {
        eprintln!("error: failed to write {}: {e}", out_path.display());
        HAD_ERRORS.store(true, Ordering::SeqCst);
        return ControlFlow::Break(());
    }

    // Tests pass `-o foo.c` and expect us to stop so rustc does not overwrite
    // that file with an rlib. Cargo passes `-o libfoo.rlib` / a binary: write a
    // sidecar `.c` and continue so metadata and rlibs are produced for `-Zbuild-std`.
    if is_c_path(&out_path) {
        ControlFlow::Break(())
    } else {
        ControlFlow::Continue(())
    }
}

fn is_host_build_script() -> bool {
    rustc_public::local_crate().name == "build_script_build"
        || std::env::args().any(|a| a.ends_with("build.rs"))
}

fn is_c_path(path: &Path) -> bool {
    path.extension().is_some_and(|e| e == "c")
}

fn output_path(crate_name: &str) -> PathBuf {
    let args: Vec<String> = std::env::args().collect();
    for (i, a) in args.iter().enumerate() {
        let p = if a == "-o" {
            args.get(i + 1).map(PathBuf::from)
        } else {
            a.strip_prefix("-o=").map(PathBuf::from)
        };
        if let Some(p) = p {
            return if is_c_path(&p) {
                p
            } else {
                p.with_extension("c")
            };
        }
    }
    PathBuf::from(format!("{crate_name}.c"))
}
