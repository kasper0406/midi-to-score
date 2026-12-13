//! Overlap window planning, padding batches, and Hann/triangular prediction stitching
//! for Model 1 and Model 2.

pub mod model1;
pub mod model2;

pub use model1::{
    plan_model1_starts, plan_model1_windows, stitch_model1_predictions, Model1StitchedPredictions,
    Model1WindowBatch, Model1WindowOutputs, Model1WindowPlan,
};
pub use model2::{
    batch_pad_bucket, build_model2_pass1_plan, finalize_stitched_voice_log_probs,
    plan_model2_pass2_batches, plan_model2_starts, stitch_model2_pass1_predictions,
    stitch_model2_pass2_predictions, Model2Pass1Batch, Model2Pass1Plan, Model2Pass1Stitched,
    Model2Pass2Batch, Model2Pass2Stitched,
};
