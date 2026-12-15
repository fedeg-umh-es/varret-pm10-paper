# Cover Letter for Submission to Environmental Modelling & Software

**Date:** [PENDIENTE: fecha de envío]  
**To:** The Editor-in-Chief and Editorial Board, *Environmental Modelling & Software*  
**Subject:** Submission of Research Paper: "Variance Retention: A Forecast-Verification Diagnostic for Skilful-but-Smoothed Point Forecasts of Daily PM10"

Dear Editors,

We submit our manuscript entitled **"Variance Retention: A Forecast-Verification Diagnostic for Skilful-but-Smoothed Point Forecasts of Daily PM10"** for consideration as a Research Paper in *Environmental Modelling & Software*.

### Context & Novelty
Deterministic air-quality forecasts are routinely verified with persistence-relative RMSE skill. We show that this score can certify forecasts that have converged to climatology: at longer lead times persistence becomes worse than the climatological mean, so a forecast that predicts values close to the mean obtains positive, statistically significant skill without carrying information beyond climatology.

We formalise **variance retention**, alpha(h) = Var(y_hat)/Var(y), as a complementary verification diagnostic and relate it exactly to the Murphy decomposition of the mean squared error through the identity alpha = (rho + delta)^2, which gives the squared-error-optimal reference alpha = rho^2. In a rolling-origin evaluation of daily PM10 at 17 heterogeneous MITECO stations, five model families and horizons of 1-7 days, we find that:
1. Direct HGB and Ridge forecasters beat persistence in all 119 station-horizon cells (significantly in 111 and 117 cells) while retaining less than half of the observed variance in 118 cells each; from h = 4 their median skill against an expanding climatological mean is 0.001 and 0.019.
2. A SARIMA baseline evaluated on common dates shows the same pattern (collapse in 113/119 cells), so the result follows from the loss function and the predictability of the series, not from a particular architecture.
3. A variance-preserving alternative (a corrected STL+Ridge model) retains more variance but is worse than climatology in every cell from h = 4, and at the 50 ug/m3 daily limit value the smoothed models detect at most 2.2% of exceedances, against 7.7% for persistence.

### Alignment with Journal Scope
Our contribution is specifically framed as a **post-evaluation diagnostic methodology for environmental software and forecast verification practice**. We provide a reproducible, open-source workflow and distil minimum reporting practices for deterministic air-quality model verification, directly aligning with *Environmental Modelling & Software*'s core focus on transparent, reproducible, and operationally relevant environmental software tools.

### Declarations
- This manuscript represents original work and has not been published previously, nor is it under consideration for publication elsewhere.
- All authors have approved the final manuscript and agree with its submission to *Environmental Modelling & Software*. [PENDIENTE: confirmar tras la revisión del coautor, Fase 4]
- The authors declare no competing financial or personal interests.
- Complete code, execution scripts, and evidence packages are publicly available at: https://github.com/fedeg-umh-es/varret-pm10-paper.

Thank you for considering our manuscript. We look forward to receiving the reviewers' feedback.

Sincerely,

**Federico García Crespi** (Corresponding Author)  
Department of Computer Engineering, Universidad Miguel Hernández, Elche, Spain  
Email: fedeg@umh.es  

**Julio Alberto Ramos Martínez**  
Department of Statistics, Mathematics and Computer Science, Universidad Miguel Hernández, Elche, Spain  
Email: j.ramos@umh.es  
