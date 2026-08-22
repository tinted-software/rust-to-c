//! rustc MIR -> C translator: the first working slice of a crustc-inspired
//! bootstrap-oriented Rust-to-C transpiler.

#![feature(rustc_private)]

extern crate rustc_driver;
extern crate rustc_interface;
extern crate rustc_middle;
extern crate rustc_public;
extern crate rustc_public_bridge;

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
use rustc_public::mir::mono::Instance;
use rustc_public::run;
use std::collections::HashSet;
use std::ops::ControlFlow;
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
        // No entry point (e.g. `--crate-type lib`): translate every local item with a body.
        for item in rustc_public::all_local_items() {
            if let Ok(instance) = Instance::try_from(item) {
                if instance.body().is_some() {
                    worklist.push(instance);
                }
            }
        }
    }

    while let Some(instance) = worklist.pop() {
        let mangled = instance.mangled_name();
        if !visited.insert(mangled) {
            continue;
        }
        if instance.body().is_none() {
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

    let c_source = codegen::emit_module(&ctx, module);
    let out_path = output_path(&crate_name);
    if let Err(e) = std::fs::write(&out_path, c_source) {
        eprintln!("error: failed to write {}: {e}", out_path.display());
        HAD_ERRORS.store(true, Ordering::SeqCst);
        return ControlFlow::Break(());
    }
    println!("{}", out_path.display());
    ControlFlow::Break(())
}

fn output_path(crate_name: &str) -> std::path::PathBuf {
    let args: Vec<String> = std::env::args().collect();
    for (i, a) in args.iter().enumerate() {
        if a == "-o" {
            if let Some(p) = args.get(i + 1) {
                return std::path::PathBuf::from(p);
            }
        } else if let Some(p) = a.strip_prefix("-o=") {
            return std::path::PathBuf::from(p);
        }
    }
    std::path::PathBuf::from(format!("{crate_name}.c"))
}
