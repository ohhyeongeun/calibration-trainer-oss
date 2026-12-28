use calibration_metrics::{
    apply_temperature_scaling, demo_pairs, evaluate_calibration, fit_temperature, load_pairs,
    round_digits, CalibrationError, CalibrationReport, RecalibrationInfo,
};
use clap::Parser;
use serde::Serialize;
use std::path::PathBuf;
use std::process::ExitCode;

#[derive(Parser, Debug)]
#[command(
    name = "calibration-metrics",
    about = "Calibration metrics & temperature scaling CLI"
)]
struct Cli {
    /// Path to exported JSON or CSV prediction log
    #[arg(long)]
    input: Option<PathBuf>,

    /// Number of equal-width bins (default: 5)
    #[arg(long, default_value_t = 5)]
    bins: usize,

    /// Run on built-in synthetic forecast dataset
    #[arg(long)]
    demo: bool,

    /// Fit temperature scaling T and report before/after
    #[arg(long)]
    recalibrate: bool,

    /// Emit report as JSON
    #[arg(long)]
    json: bool,
}

#[derive(Serialize)]
struct JsonOutput {
    #[serde(flatten)]
    report: CalibrationReport,
    #[serde(skip_serializing_if = "Option::is_none")]
    recalibration: Option<RecalibrationInfo>,
}

fn run(cli: Cli) -> Result<u8, CalibrationError> {
    let pairs = if cli.demo {
        demo_pairs()
    } else if let Some(ref path) = cli.input {
        load_pairs(path)?
    } else {
        println!("Error: specify --input <file.json|file.csv> or --demo");
        return Ok(1);
    };

    let report = evaluate_calibration(&pairs, cli.bins)?;
    let recal_info = if cli.recalibrate {
        let t_opt = fit_temperature(&pairs, 0.2, 5.0, 40)?;
        let scaled = apply_temperature_scaling(&pairs, t_opt)?;
        let after = evaluate_calibration(&scaled, cli.bins)?;
        Some(RecalibrationInfo {
            temperature: round_digits(t_opt, 4),
            brier_after: round_digits(after.brier_score, 6),
            ece_after: round_digits(after.ece, 6),
            log_loss_after: round_digits(after.log_loss, 6),
        })
    } else {
        None
    };

    if cli.json {
        let payload = JsonOutput {
            report,
            recalibration: recal_info,
        };
        let text = serde_json::to_string_pretty(&payload)
            .map_err(|e| CalibrationError(e.to_string()))?;
        println!("{text}");
        return Ok(0);
    }

    println!("Calibration Report (n={}, bins={})", report.n, cli.bins);
    println!("{}", "=".repeat(56));
    println!("Mean prediction     : {:.4}", report.mean_prediction);
    println!("Empirical base rate : {:.4}", report.base_rate);
    println!("Overconfidence bias : {:+.4}", report.overconfidence_bias);
    println!("Brier score         : {:.4}", report.brier_score);
    println!("Binned Brier        : {:.4}", report.binned_brier_score);
    println!("Raw - binned gap    : {:+.4}", report.binning_residual);
    println!("  - Reliability     : {:.4}", report.reliability);
    println!("  - Resolution      : {:.4}", report.resolution);
    println!("  - Uncertainty     : {:.4}", report.uncertainty);
    println!("ECE / MCE           : {:.4} / {:.4}", report.ece, report.mce);
    println!("Log loss            : {:.4}", report.log_loss);
    if let Some(recal) = recal_info {
        println!("{}", "-".repeat(56));
        println!(
            "Temperature Scaling : T={:.4} | Brier {:.4}->{:.4} | ECE {:.4}->{:.4} | LogLoss {:.4}->{:.4}",
            recal.temperature,
            report.brier_score,
            recal.brier_after,
            report.ece,
            recal.ece_after,
            report.log_loss,
            recal.log_loss_after
        );
    }
    Ok(0)
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(code) => ExitCode::from(code),
        Err(err) => {
            eprintln!("Error: {err}");
            ExitCode::from(1)
        }
    }
}
