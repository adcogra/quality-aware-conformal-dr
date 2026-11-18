Table skeleton (test)

| Regime | All | Good | Usable | Reject | Usable+Reject |
| --- | --- | --- | --- | --- | --- |
| a | 0.948 [0.942, 0.954] (n=12142) | 0.953 [0.944, 0.962] (n=4918) | 0.949 [0.933, 0.964] (n=1893) | 0.915 [0.897, 0.931] (n=1645) | 0.935 [0.923, 0.946] (n=3538) |
| b | 0.951 [0.945, 0.957] (n=12142) | 0.953 [0.943, 0.963] (n=4918) | 0.958 [0.945, 0.970] (n=1893) | 0.918 [0.900, 0.934] (n=1645) | 0.941 [0.930, 0.951] (n=3538) |
| c | 0.950 [0.944, 0.955] (n=12142) | 0.953 [0.944, 0.963] (n=4918) | 0.951 [0.936, 0.964] (n=1893) | 0.913 [0.895, 0.930] (n=1645) | 0.935 [0.923, 0.946] (n=3538) |

| Regime | LAC grouping | Coverage Good | Coverage Usable | Coverage Reject | Reject class 1 | Missed referables in Reject |
| --- | --- | --- | --- | --- | --- | --- |
| a | marginal | 0.912 | 0.909 | 0.837 | 0.655 | 0.213 |
| a | marginal_x_class | 0.923 | 0.906 | 0.827 | 0.930 | 0.070 |
| a | mondrian_eyeq | 0.893 | 0.917 | 0.907 | 0.752 | 0.248 |
| a | mondrian_eyeq_x_class | 0.898 | 0.903 | 0.889 | 0.914 | 0.086 |
| a | mondrian_pred | 0.900 | 0.911 | 0.900 | 0.736 | 0.255 |
| a | mondrian_pred_x_class | 0.901 | 0.901 | 0.886 | 0.916 | 0.084 |
| b | marginal | 0.912 | 0.912 | 0.838 | 0.620 | 0.255 |
| b | marginal_x_class | 0.920 | 0.901 | 0.835 | 0.908 | 0.092 |
| b | mondrian_eyeq | 0.896 | 0.922 | 0.905 | 0.725 | 0.275 |
| b | mondrian_eyeq_x_class | 0.905 | 0.907 | 0.891 | 0.916 | 0.084 |
| b | mondrian_pred | 0.901 | 0.911 | 0.897 | 0.710 | 0.286 |
| b | mondrian_pred_x_class | 0.904 | 0.895 | 0.882 | 0.905 | 0.095 |
| c | marginal | 0.916 | 0.911 | 0.832 | 0.620 | 0.231 |
| c | marginal_x_class | 0.923 | 0.907 | 0.823 | 0.923 | 0.077 |
| c | mondrian_eyeq | 0.901 | 0.915 | 0.906 | 0.741 | 0.259 |
| c | mondrian_eyeq_x_class | 0.908 | 0.907 | 0.896 | 0.912 | 0.088 |
| c | mondrian_pred | 0.902 | 0.909 | 0.902 | 0.730 | 0.264 |
| c | mondrian_pred_x_class | 0.914 | 0.898 | 0.883 | 0.905 | 0.095 |

| Family | Step | Criterion | 95% CI | Met | Confirmatory | Accepted |
| --- | --- | --- | --- | --- | --- | --- |
| H1 (fixed sequence) | b-a Usable+Reject (gain) | lower_gt 0.0 | [0.0023, 0.0101] | True | True | True |
| H1 (fixed sequence) | b-a Good (non-inferiority) | lower_gt -0.01 | [-0.0033, 0.0033] | True | True | True |
| H1 (fixed sequence) | c-a Usable+Reject (gain) | lower_gt 0.0 | [-0.0044, 0.0042] | False | True | False |
| H1 (fixed sequence) | c-a Good (non-inferiority) | lower_gt -0.01 | [-0.0033, 0.0038] | True | False | False |
| H3 LAC, primary (conditional on calib_C; regime a, secondary regime) | H3a marginal | upper_lt 0.9 | [0.8177, 0.8556] | True | True | True |
| H3 LAC, primary (conditional on calib_C; regime a, secondary regime) | H3b mondrian_eyeq | lower_ge 0.87 | [0.8919, 0.9213] | True | True | True |
| H3 LAC, primary (conditional on calib_C; regime a, secondary regime) | H3c mondrian_pred | lower_ge 0.87 | [0.8838, 0.9144] | True | True | True |
| H3 APS, secondary (conditional on calib_C; regime a, secondary regime) | H3a marginal | upper_lt 0.9 | [0.8934, 0.9221] | False | True | False |
| H3 APS, secondary (conditional on calib_C; regime a, secondary regime) | H3b mondrian_eyeq | lower_ge 0.87 | [0.8934, 0.9221] | True | False | False |
| H3 APS, secondary (conditional on calib_C; regime a, secondary regime) | H3c mondrian_pred | lower_ge 0.87 | [0.8882, 0.9174] | True | False | False |
| H3 LAC, primary (calib_C resampled, secondary; regime a, secondary regime) | H3a marginal | upper_lt 0.9 | [0.8108, 0.8589] | True | True | True |
| H3 LAC, primary (calib_C resampled, secondary; regime a, secondary regime) | H3b mondrian_eyeq | lower_ge 0.87 | [0.8748, 0.9351] | True | True | True |
| H3 LAC, primary (calib_C resampled, secondary; regime a, secondary regime) | H3c mondrian_pred | lower_ge 0.87 | [0.8687, 0.9260] | False | True | False |
| H3 APS, secondary (calib_C resampled, secondary; regime a, secondary regime) | H3a marginal | upper_lt 0.9 | [0.8926, 0.9210] | False | True | False |
| H3 APS, secondary (calib_C resampled, secondary; regime a, secondary regime) | H3b mondrian_eyeq | lower_ge 0.87 | [0.8741, 0.9247] | True | False | False |
| H3 APS, secondary (calib_C resampled, secondary; regime a, secondary regime) | H3c mondrian_pred | lower_ge 0.87 | [0.8789, 0.9224] | True | False | False |
| H3 LAC, primary (conditional on calib_C; regime b, secondary regime) | H3a marginal | upper_lt 0.9 | [0.8177, 0.8566] | True | True | True |
| H3 LAC, primary (conditional on calib_C; regime b, secondary regime) | H3b mondrian_eyeq | lower_ge 0.87 | [0.8885, 0.9200] | True | True | True |
| H3 LAC, primary (conditional on calib_C; regime b, secondary regime) | H3c mondrian_pred | lower_ge 0.87 | [0.8805, 0.9124] | True | True | True |
| H3 APS, secondary (conditional on calib_C; regime b, secondary regime) | H3a marginal | upper_lt 0.9 | [0.8798, 0.9105] | False | True | False |
| H3 APS, secondary (conditional on calib_C; regime b, secondary regime) | H3b mondrian_eyeq | lower_ge 0.87 | [0.8918, 0.9198] | True | False | False |
| H3 APS, secondary (conditional on calib_C; regime b, secondary regime) | H3c mondrian_pred | lower_ge 0.87 | [0.8788, 0.9096] | True | False | False |
| H3 LAC, primary (calib_C resampled, secondary; regime b, secondary regime) | H3a marginal | upper_lt 0.9 | [0.8144, 0.8620] | True | True | True |
| H3 LAC, primary (calib_C resampled, secondary; regime b, secondary regime) | H3b mondrian_eyeq | lower_ge 0.87 | [0.8717, 0.9263] | True | True | True |
| H3 LAC, primary (calib_C resampled, secondary; regime b, secondary regime) | H3c mondrian_pred | lower_ge 0.87 | [0.8651, 0.9180] | False | True | False |
| H3 APS, secondary (calib_C resampled, secondary; regime b, secondary regime) | H3a marginal | upper_lt 0.9 | [0.8875, 0.9157] | False | True | False |
| H3 APS, secondary (calib_C resampled, secondary; regime b, secondary regime) | H3b mondrian_eyeq | lower_ge 0.87 | [0.8807, 0.9284] | True | False | False |
| H3 APS, secondary (calib_C resampled, secondary; regime b, secondary regime) | H3c mondrian_pred | lower_ge 0.87 | [0.8790, 0.9220] | True | False | False |
| H3 LAC, primary (conditional on calib_C; regime c, primary regime) | H3a marginal | upper_lt 0.9 | [0.8119, 0.8497] | True | True | True |
| H3 LAC, primary (conditional on calib_C; regime c, primary regime) | H3b mondrian_eyeq | lower_ge 0.87 | [0.8904, 0.9211] | True | True | True |
| H3 LAC, primary (conditional on calib_C; regime c, primary regime) | H3c mondrian_pred | lower_ge 0.87 | [0.8849, 0.9164] | True | True | True |
| H3 APS, secondary (conditional on calib_C; regime c, primary regime) | H3a marginal | upper_lt 0.9 | [0.8944, 0.9227] | False | True | False |
| H3 APS, secondary (conditional on calib_C; regime c, primary regime) | H3b mondrian_eyeq | lower_ge 0.87 | [0.8941, 0.9220] | True | False | False |
| H3 APS, secondary (conditional on calib_C; regime c, primary regime) | H3c mondrian_pred | lower_ge 0.87 | [0.8855, 0.9148] | True | False | False |
| H3 LAC, primary (calib_C resampled, secondary; regime c, primary regime) | H3a marginal | upper_lt 0.9 | [0.8092, 0.8570] | True | True | True |
| H3 LAC, primary (calib_C resampled, secondary; regime c, primary regime) | H3b mondrian_eyeq | lower_ge 0.87 | [0.8759, 0.9309] | True | True | True |
| H3 LAC, primary (calib_C resampled, secondary; regime c, primary regime) | H3c mondrian_pred | lower_ge 0.87 | [0.8709, 0.9244] | True | True | True |
| H3 APS, secondary (calib_C resampled, secondary; regime c, primary regime) | H3a marginal | upper_lt 0.9 | [0.8907, 0.9188] | False | True | False |
| H3 APS, secondary (calib_C resampled, secondary; regime c, primary regime) | H3b mondrian_eyeq | lower_ge 0.87 | [0.8747, 0.9245] | True | False | False |
| H3 APS, secondary (calib_C resampled, secondary; regime c, primary regime) | H3c mondrian_pred | lower_ge 0.87 | [0.8768, 0.9184] | True | False | False |
| H2 (regime a, secondary regime) | real (EyeQ) | lower_gt 0.0 | [0.2271, 0.2713] | True |  | True |
| H2 (regime a, secondary regime) | synthetic (level) | lower_gt 0.0 | [0.3503, 0.3781] | True |  | True |
| H2 (regime a, secondary regime) | epistemic minus aleatoric (EyeQ) | lower_gt 0.0 | [-0.1508, -0.1286] | False |  | False |
| H2 (regime b, secondary regime) | real (EyeQ) | lower_gt 0.0 | [0.2093, 0.2525] | True |  | True |
| H2 (regime b, secondary regime) | synthetic (level) | lower_gt 0.0 | [0.1554, 0.1851] | True |  | True |
| H2 (regime b, secondary regime) | epistemic minus aleatoric (EyeQ) | lower_gt 0.0 | [-0.1545, -0.1321] | False |  | False |
| H2 (regime c, primary) | real (EyeQ) | lower_gt 0.0 | [0.2146, 0.2567] | True |  | True |
| H2 (regime c, primary) | synthetic (level) | lower_gt 0.0 | [0.1068, 0.1352] | True |  | True |
| H2 (regime c, primary) | epistemic minus aleatoric (EyeQ) | lower_gt 0.0 | [-0.1188, -0.0909] | False |  | False |
