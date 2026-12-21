//! Overlap window planning, padding batches, and Hann/triangular prediction stitching
//! for Model 1 and Model 2.

pub mod model1;
pub mod model2;

pub use model1::{
    apply_m1_calibration_once, apply_m1_event_bias_once, blend_m1_emissions_log_domain, plan_model1_long_windows,
    plan_model1_starts, plan_model1_windows, plan_model1_windows_v13, stitch_model1_predictions,
    stitch_model1_v13_55, stitch_model1_v14_log_55, Model1LongWindowPlan,
    Model1StitchedPredictions, Model1StitchedPredictions55, Model1WindowBatch,
    Model1WindowBatchV13, Model1WindowOutputs, Model1WindowPlan, Model1WindowPlanV13,
};
pub use model2::{
    batch_pad_bucket, build_model2_pass1_plan, finalize_stitched_voice_log_probs,
    plan_model2_pass2_batches, plan_model2_starts, stitch_model2_pass1_predictions,
    stitch_model2_pass2_predictions, Model2Pass1Batch, Model2Pass1Plan, Model2Pass1Stitched,
    Model2Pass2Batch, Model2Pass2Stitched,
};
