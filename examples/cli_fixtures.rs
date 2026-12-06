//! Generate the offline CLI walkthrough inputs.

#[path = "../tests/support/cli_fixtures.rs"]
mod fixtures;

use std::env;
use std::path::Path;
use std::process::ExitCode;

fn main() -> ExitCode {
    let mut args = env::args_os().skip(1);
    if let (Some(dir), None) = (args.next(), args.next()) {
        return match fixtures::write(Path::new(&dir)) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!(
                    "cannot write fixtures to {}: {err}",
                    Path::new(&dir).display()
                );
                ExitCode::FAILURE
            }
        };
    }
    eprintln!("usage: cli_fixtures <output-directory>");
    ExitCode::FAILURE
}
