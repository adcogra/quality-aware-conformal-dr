Table skeleton (test)

| Regime | All | Good | Usable | Reject | Usable+Reject |
| --- | --- | --- | --- | --- | --- |
| a | 0.948 [0.942, 0.954] (n=12142) | 0.953 [0.943, 0.962] (n=4918) | 0.954 [0.940, 0.967] (n=1893) | 0.917 [0.900, 0.933] (n=1645) | 0.938 [0.926, 0.948] (n=3538) |
| b | 0.950 [0.943, 0.956] (n=12142) | 0.952 [0.943, 0.962] (n=4918) | 0.956 [0.941, 0.968] (n=1893) | 0.920 [0.903, 0.936] (n=1645) | 0.941 [0.930, 0.951] (n=3538) |
| c | 0.949 [0.942, 0.954] (n=12142) | 0.952 [0.941, 0.961] (n=4918) | 0.954 [0.939, 0.966] (n=1893) | 0.915 [0.896, 0.932] (n=1645) | 0.937 [0.925, 0.948] (n=3538) |

| Regime | LAC grouping | Coverage Good | Coverage Usable | Coverage Reject | Reject class 1 | Missed referables in Reject |
| --- | --- | --- | --- | --- | --- | --- |
| a | marginal | 0.916 | 0.907 | 0.843 | 0.580 | 0.275 |
| a | marginal_x_class | 0.927 | 0.905 | 0.818 | 0.927 | 0.073 |
| a | mondrian_eyeq | 0.899 | 0.919 | 0.906 | 0.705 | 0.295 |
| a | mondrian_eyeq_x_class | 0.893 | 0.904 | 0.905 | 0.923 | 0.077 |
| a | mondrian_pred | 0.900 | 0.909 | 0.895 | 0.688 | 0.312 |
| a | mondrian_pred_x_class | 0.893 | 0.901 | 0.891 | 0.925 | 0.075 |
| b | marginal | 0.915 | 0.910 | 0.832 | 0.657 | 0.198 |
| b | marginal_x_class | 0.928 | 0.902 | 0.823 | 0.927 | 0.073 |
| b | mondrian_eyeq | 0.901 | 0.915 | 0.903 | 0.752 | 0.248 |
| b | mondrian_eyeq_x_class | 0.897 | 0.904 | 0.892 | 0.914 | 0.086 |
| b | mondrian_pred | 0.904 | 0.908 | 0.900 | 0.752 | 0.248 |
| b | mondrian_pred_x_class | 0.900 | 0.899 | 0.885 | 0.923 | 0.077 |
| c | marginal | 0.918 | 0.910 | 0.833 | 0.626 | 0.242 |
| c | marginal_x_class | 0.929 | 0.903 | 0.823 | 0.923 | 0.077 |
| c | mondrian_eyeq | 0.905 | 0.915 | 0.909 | 0.752 | 0.248 |
| c | mondrian_eyeq_x_class | 0.905 | 0.909 | 0.894 | 0.912 | 0.088 |
| c | mondrian_pred | 0.907 | 0.908 | 0.900 | 0.736 | 0.259 |
| c | mondrian_pred_x_class | 0.905 | 0.904 | 0.887 | 0.910 | 0.090 |

| Family | Step | Criterion | 95% CI | Met | Confirmatory | Accepted |
| --- | --- | --- | --- | --- | --- | --- |
| H1 (fixed sequence) | b-a Usable+Reject (gain) | lower_gt 0.0 | [-0.0004, 0.0067] | False | True | False |
| H1 (fixed sequence) | b-a Good (non-inferiority) | lower_gt -0.01 | [-0.0039, 0.0025] | True | False | False |
| H1 (fixed sequence) | c-a Usable+Reject (gain) | lower_gt 0.0 | [-0.0052, 0.0033] | False | False | False |
| H1 (fixed sequence) | c-a Good (non-inferiority) | lower_gt -0.01 | [-0.0053, 0.0025] | True | False | False |
| H3 LAC, primary (conditional on calib_C; regime a, secondary regime) | H3a marginal | upper_lt 0.9 | [0.8238, 0.8616] | True | True | True |
| H3 LAC, primary (conditional on calib_C; regime a, secondary regime) | H3b mondrian_eyeq | lower_ge 0.87 | [0.8906, 0.9215] | True | True | True |
| H3 LAC, primary (conditional on calib_C; regime a, secondary regime) | H3c mondrian_pred | lower_ge 0.87 | [0.8787, 0.9109] | True | True | True |
| H3 APS, secondary (conditional on calib_C; regime a, secondary regime) | H3a marginal | upper_lt 0.9 | [0.8886, 0.9171] | False | True | False |
| H3 APS, secondary (conditional on calib_C; regime a, secondary regime) | H3b mondrian_eyeq | lower_ge 0.87 | [0.8880, 0.9163] | True | False | False |
| H3 APS, secondary (conditional on calib_C; regime a, secondary regime) | H3c mondrian_pred | lower_ge 0.87 | [0.8890, 0.9178] | True | False | False |
| H3 LAC, primary (calib_C resampled, secondary; regime a, secondary regime) | H3a marginal | upper_lt 0.9 | [0.8189, 0.8641] | True | True | True |
| H3 LAC, primary (calib_C resampled, secondary; regime a, secondary regime) | H3b mondrian_eyeq | lower_ge 0.87 | [0.8743, 0.9312] | True | True | True |
| H3 LAC, primary (calib_C resampled, secondary; regime a, secondary regime) | H3c mondrian_pred | lower_ge 0.87 | [0.8651, 0.9190] | False | True | False |
| H3 APS, secondary (calib_C resampled, secondary; regime a, secondary regime) | H3a marginal | upper_lt 0.9 | [0.8892, 0.9183] | False | True | False |
| H3 APS, secondary (calib_C resampled, secondary; regime a, secondary regime) | H3b mondrian_eyeq | lower_ge 0.87 | [0.8774, 0.9273] | True | False | False |
| H3 APS, secondary (calib_C resampled, secondary; regime a, secondary regime) | H3c mondrian_pred | lower_ge 0.87 | [0.8820, 0.9239] | True | False | False |
| H3 LAC, primary (conditional on calib_C; regime b, secondary regime) | H3a marginal | upper_lt 0.9 | [0.8121, 0.8502] | True | True | True |
| H3 LAC, primary (conditional on calib_C; regime b, secondary regime) | H3b mondrian_eyeq | lower_ge 0.87 | [0.8873, 0.9178] | True | True | True |
| H3 LAC, primary (conditional on calib_C; regime b, secondary regime) | H3c mondrian_pred | lower_ge 0.87 | [0.8851, 0.9152] | True | True | True |
| H3 APS, secondary (conditional on calib_C; regime b, secondary regime) | H3a marginal | upper_lt 0.9 | [0.8926, 0.9210] | False | True | False |
| H3 APS, secondary (conditional on calib_C; regime b, secondary regime) | H3b mondrian_eyeq | lower_ge 0.87 | [0.8958, 0.9237] | True | False | False |
| H3 APS, secondary (conditional on calib_C; regime b, secondary regime) | H3c mondrian_pred | lower_ge 0.87 | [0.8916, 0.9199] | True | False | False |
| H3 LAC, primary (calib_C resampled, secondary; regime b, secondary regime) | H3a marginal | upper_lt 0.9 | [0.8070, 0.8522] | True | True | True |
| H3 LAC, primary (calib_C resampled, secondary; regime b, secondary regime) | H3b mondrian_eyeq | lower_ge 0.87 | [0.8718, 0.9226] | True | True | True |
| H3 LAC, primary (calib_C resampled, secondary; regime b, secondary regime) | H3c mondrian_pred | lower_ge 0.87 | [0.8612, 0.9172] | False | True | False |
| H3 APS, secondary (calib_C resampled, secondary; regime b, secondary regime) | H3a marginal | upper_lt 0.9 | [0.8913, 0.9184] | False | True | False |
| H3 APS, secondary (calib_C resampled, secondary; regime b, secondary regime) | H3b mondrian_eyeq | lower_ge 0.87 | [0.8742, 0.9226] | True | False | False |
| H3 APS, secondary (calib_C resampled, secondary; regime b, secondary regime) | H3c mondrian_pred | lower_ge 0.87 | [0.8795, 0.9201] | True | False | False |
| H3 LAC, primary (conditional on calib_C; regime c, primary regime) | H3a marginal | upper_lt 0.9 | [0.8134, 0.8515] | True | True | True |
| H3 LAC, primary (conditional on calib_C; regime c, primary regime) | H3b mondrian_eyeq | lower_ge 0.87 | [0.8934, 0.9231] | True | True | True |
| H3 LAC, primary (conditional on calib_C; regime c, primary regime) | H3c mondrian_pred | lower_ge 0.87 | [0.8839, 0.9144] | True | True | True |
| H3 APS, secondary (conditional on calib_C; regime c, primary regime) | H3a marginal | upper_lt 0.9 | [0.8941, 0.9224] | False | True | False |
| H3 APS, secondary (conditional on calib_C; regime c, primary regime) | H3b mondrian_eyeq | lower_ge 0.87 | [0.8953, 0.9235] | True | False | False |
| H3 APS, secondary (conditional on calib_C; regime c, primary regime) | H3c mondrian_pred | lower_ge 0.87 | [0.8909, 0.9189] | True | False | False |
| H3 LAC, primary (calib_C resampled, secondary; regime c, primary regime) | H3a marginal | upper_lt 0.9 | [0.8089, 0.8546] | True | True | True |
| H3 LAC, primary (calib_C resampled, secondary; regime c, primary regime) | H3b mondrian_eyeq | lower_ge 0.87 | [0.8731, 0.9329] | True | True | True |
| H3 LAC, primary (calib_C resampled, secondary; regime c, primary regime) | H3c mondrian_pred | lower_ge 0.87 | [0.8619, 0.9178] | False | True | False |
| H3 APS, secondary (calib_C resampled, secondary; regime c, primary regime) | H3a marginal | upper_lt 0.9 | [0.8947, 0.9229] | False | True | False |
| H3 APS, secondary (calib_C resampled, secondary; regime c, primary regime) | H3b mondrian_eyeq | lower_ge 0.87 | [0.8759, 0.9251] | True | False | False |
| H3 APS, secondary (calib_C resampled, secondary; regime c, primary regime) | H3c mondrian_pred | lower_ge 0.87 | [0.8814, 0.9223] | True | False | False |
| H2 (regime a, secondary regime) | real (EyeQ) | lower_gt 0.0 | [0.3331, 0.3721] | True |  | True |
| H2 (regime a, secondary regime) | synthetic (level) | lower_gt 0.0 | [0.3423, 0.3673] | True |  | True |
| H2 (regime a, secondary regime) | epistemic minus aleatoric (EyeQ) | lower_gt 0.0 | [-0.0755, -0.0509] | False |  | False |
| H2 (regime b, secondary regime) | real (EyeQ) | lower_gt 0.0 | [0.2623, 0.3045] | True |  | True |
| H2 (regime b, secondary regime) | synthetic (level) | lower_gt 0.0 | [0.2242, 0.2516] | True |  | True |
| H2 (regime b, secondary regime) | epistemic minus aleatoric (EyeQ) | lower_gt 0.0 | [-0.1075, -0.0827] | False |  | False |
| H2 (regime c, primary) | real (EyeQ) | lower_gt 0.0 | [0.2732, 0.3160] | True |  | True |
| H2 (regime c, primary) | synthetic (level) | lower_gt 0.0 | [0.1331, 0.1603] | True |  | True |
| H2 (regime c, primary) | epistemic minus aleatoric (EyeQ) | lower_gt 0.0 | [-0.1080, -0.0859] | False |  | False |
