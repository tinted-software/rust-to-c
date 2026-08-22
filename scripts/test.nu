#!/usr/bin/env nu
# Builds and tests the rust-to-c translator, then cleans up the temp
# directories the integration tests (tests/basic.rs) leave behind under
# the system temp dir (they aren't self-cleaning).

def main [
    --test-filter: string = "" # optional substring passed to `cargo test`
] {
    let repo_root = ($env.FILE_PWD | path dirname)

    cd $repo_root

    print "==> cargo build"
    cargo build
    if $env.LAST_EXIT_CODE != 0 {
        error make { msg: "cargo build failed" }
    }

    print "==> cargo test"
    if ($test_filter | is-empty) {
        cargo test
    } else {
        cargo test $test_filter
    }
    let test_exit = $env.LAST_EXIT_CODE

    print "==> cleaning up leftover test temp dirs"
    let leftovers = (glob (["/tmp", "rust-to-c-test-*"] | path join))
    if ($leftovers | is-not-empty) {
        $leftovers | each { |dir| rm -rf $dir }
        print $"removed ($leftovers | length) temp dir\(s\)"
    }

    if $test_exit != 0 {
        error make { msg: "cargo test failed" }
    }
    print "==> all tests passed"
}
