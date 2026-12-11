# Pasajes originales del caso STL+Ridge

Commit base: `4a49b08b041c578ec5981dc1472125b2af0a4d59`. Las rutas `submission_package/ems/paper_a_ems.tex` y `paper_a_ems.tex` compartían el blob `8c0eac6cca28054cb8934a2da3456042e373e591`. Los bloques reproducen literalmente la fuente y el contexto, incluidos los pasajes retirados. Son material histórico del caso, sin vigencia como conclusiones.

## Líneas 40–46

```latex
\begin{abstract}
Verification of deterministic air-quality forecasts relies heavily on persistence-relative RMSE skill, yet a forecast can be certified as skilful while its trajectory is dynamically over-smoothed. We introduce variance retention as a complementary verification diagnostic and quantify this skill--fidelity tension in a rolling-origin multi-horizon evaluation ($h=1,\ldots,7$) over 17 heterogeneous stations from the Spanish MITECO monitoring network, using persistence as an explicit baseline.

Five model families are compared: two direct lag-only machine-learning forecasters (HGB direct and Ridge direct), a classical statistical baseline (SARIMA), a variance-preserving reference (seasonal naive), and a decomposition-based control (STL+Ridge). Direct HGB and Ridge achieve positive RMSE skill in all station--horizon cells and are frequently significantly better than persistence under BH-adjusted Diebold--Mariano tests, yet they exhibit near-universal variance collapse ($\alpha<0.5$) in 118/119 cells each. SARIMA partially reproduces the same pattern, collapsing in 110/119 cells. Seasonal naive preserves variance but does not improve RMSE on median, whereas STL+Ridge preserves or inflates variance and attains high exceedance recall at the cost of poor RMSE skill and many false alarms.

The results show that maximising RMSE skill alone is insufficient for operational use: performance must be diagnosed jointly in terms of baseline-relative accuracy, dynamic fidelity (variance retention), and event-detection behaviour.
\end{abstract}
```

## Líneas 60–77

```latex
To address this gap, we introduce variance retention as a post-evaluation diagnostic layer to read dynamic fidelity alongside RMSE-based skill in a rolling-origin daily PM$_{10}$ study. We complement the joint skill–fidelity reading with (i) bootstrap intervals for the variance-retention ratio $\alpha$, (ii) threshold-sensitivity checks for the collapse convention, (iii) BH-adjusted Diebold–Mariano tests against persistence, (iv) exceedance diagnostics for episode sensitivity and false alarms, and (v) a Murphy decomposition to connect the empirical patterns to forecast verification theory \cite{murphy1988}.

We further ask whether the skill–fidelity tension is specific to direct lag-only ML forecasters or also appears in classical statistical and decomposition-based alternatives.

\paragraph{Contributions.} This paper contributes to forecast-verification
practice, not to forecasting methodology or atmospheric-process understanding.
Specifically: (i) we formalise \emph{variance retention} $\alpha(h)$ as a
bounded, post-hoc verification diagnostic that complements persistence-relative
skill by exposing amplitude collapse in deterministic point forecasts, together
with an interpretive skill--retention template (Table~\ref{tab:interpretive});
(ii) across 17 heterogeneous PM$_{10}$ stations and five model families, we show
that statistically significant RMSE gains over persistence (BH-adjusted
Diebold--Mariano) routinely coexist with near-universal variance collapse and
degraded event detection, and we connect this pattern to a Murphy decomposition
of mean squared error; and (iii) we distil a minimum set of reporting practices
for verifying deterministic air-quality forecasts. The claims are deliberately
bounded to the evaluated setting and are not offered as a general theory of
forecast skill.
```

## Líneas 139–139

```latex
Five diagnostic comparators are evaluated. HGB direct and Ridge direct are direct lag-feature ML forecasters. SARIMA is included as a sparse classical statistical baseline. STL+Ridge is a decomposition-based variant used to test whether explicit seasonal separation can preserve trajectory variability. Seasonal naive is included as a variance-preserving seasonal reference. These models are not used as a leaderboard of optimised forecasting systems, but as diagnostic contrasts for separating baseline-relative accuracy from trajectory fidelity.
```

## Líneas 195–195

```latex
The five-model evaluation produces a unified station$\times$model$\times$horizon table with 595 rows (17 stations $\times$ 5 models $\times$ 7 horizons) containing persistence-relative RMSE skill, variance retention $\alpha$, Skill$_{VP}$, and bootstrap confidence intervals (\texttt{alpha\_ci\_low}, \texttt{alpha\_ci\_high}). Repository scripts regenerate all manuscript tables and figures from the underlying forecast outputs, enabling inspection of post-evaluation assumptions (horizon structure, baseline definition, and preprocessing boundaries) and reproducible recomputation of the diagnostic layer \cite{sandve2013}.
```

## Líneas 201–212

```latex
\subsection{Five-model diagnostic summary}
\label{sec:results_five_model_summary}

Across 17 stations and seven forecast horizons, direct HGB and Ridge achieve positive RMSE skill in all station-horizon cells but show near-universal variance collapse. HGB collapses in 118/119 cells (99.2\%) and Ridge in 118/119 cells (99.2\%), with only two $h=1$ point-estimate exceptions: Huesca for HGB ($\alpha = 0.544$) and Barcelona Vall d'Hebron for Ridge ($\alpha = 0.502$). SARIMA exhibits a similar but slightly less extreme pattern, collapsing in 110/119 cells (92.4\%). Seasonal naive preserves variance (0/119 collapsed cells) but has slightly negative median skill, whereas STL+Ridge avoids variance collapse but inflates variability and performs substantially worse in RMSE skill. Thus, the observed trade-off is not a simple model ranking problem: models can be significantly skillful in RMSE while dynamically over-smoothed, or dynamically variable while inaccurate.

\input{model_family_diagnostic_summary.tex}

Under the ``near-ideal'' criterion (Skill $>0$ and $\alpha \geq 0.8$), no non-naive evaluated model attains any near-ideal cell: HGB direct, Ridge direct, SARIMA, and STL+Ridge each have 0/119 near-ideal cells. Seasonal naive contributes 20/119 near-ideal cells, but it is a naive reference and should not be interpreted as a superior predictive model.

\subsection{Horizon profiles of skill and variance retention}

To make the multi-horizon behaviour readable in the main text, we summarise horizon profiles using station-wise medians and interquartile ranges (IQR). Figure~\ref{fig:skill_profiles} reports median persistence-relative RMSE skill by horizon, and Figure~\ref{fig:alpha_profiles} reports the corresponding variance-retention ratio $\alpha$. The detailed three-model horizon table used in early diagnostic development is provided in the Supplementary Material.
```

## Líneas 217–217

```latex
  \caption{Median persistence-relative RMSE skill by forecast horizon across 17 PM$_{10}$ stations. Shaded bands denote interquartile ranges across stations. HGB, Ridge, and SARIMA retain positive median skill, whereas seasonal naive remains close to persistence and STL+Ridge is substantially worse than persistence.}
```

## Líneas 224–224

```latex
  \caption{Median variance-retention ratio by forecast horizon across 17 PM$_{10}$ stations. The grey region indicates collapsed variance ($\alpha < 0.5$), and the green band indicates near-retained variance. HGB, Ridge, and SARIMA rapidly enter the collapsed region, while seasonal naive remains close to $\alpha = 1$ and STL+Ridge preserves or inflates variance.}
```

## Líneas 230–250

```latex
Figure~\ref{fig:skill_alpha_space} provides a single-reading diagnostic summary of the skill--fidelity trade-off (cf. joint-performance summaries in \cite{taylor2001}).

\begin{figure}[t]
  \centering
  \includegraphics[width=\linewidth]{figure5_scatter_skill_alpha.pdf}
  \caption{Skill-retention diagnostic by model. Points show model-level medians across station-horizon cells, and error bars show interquartile ranges. HGB, Ridge, and SARIMA occupy the skillful-but-collapsed region, seasonal naive lies near retained variance but near-zero skill, and STL+Ridge preserves or inflates variance while losing RMSE skill.}
  \label{fig:skill_alpha_space}
\end{figure}

\subsection{SARIMA and STL+Ridge as diagnostic controls}

SARIMA and STL+Ridge were included to test whether the skill--variance trade-off is specific to direct lag-only ML. SARIMA behaves similarly to HGB and Ridge: it obtains positive median RMSE skill (0.208) but collapses in 110/119 cells (92.4\%). STL+Ridge provides the opposite control case. It avoids variance collapse in all cells and has median $\alpha = 1.399$, but its median RMSE skill is strongly negative ($-1.107$) and all 119 station-horizon cells are significantly worse than persistence under the BH-adjusted DM test. This result shows that preserving amplitude is necessary but not sufficient: the retained variability must also be phase-aligned and forecast-relevant.

\subsection{Sensitivity to the $\alpha$ threshold}

The conclusion is robust to threshold perturbations. At $\alpha < 0.4$, HGB and Ridge still collapse in 92.4\% and 89.9\% of cells, respectively; at $\alpha < 0.5$ both collapse in 99.2\%; and at $\alpha < 0.6$ both collapse in 100.0\%. SARIMA also remains highly collapsed across this range (89.9\%, 92.4\%, and 96.6\%, respectively). Seasonal naive and STL+Ridge remain non-collapsed at these thresholds. The threshold $\alpha = 0.5$ is therefore not driving the qualitative conclusion, although it should be interpreted as a diagnostic convention rather than a universal physical boundary.

\begin{figure}[t]
  \centering
  \includegraphics[width=\linewidth]{figure_threshold_sensitivity.pdf}
  \caption{Sensitivity of the variance-collapse diagnostic to the $\alpha$ threshold. Collapse remains near-universal for HGB and Ridge across reasonable thresholds around $\alpha = 0.5$, and SARIMA follows the same qualitative pattern. Seasonal naive and STL+Ridge remain non-collapsed over the same range, showing that the diagnostic separates smoothed forecasts from variance-preserving or variance-inflating alternatives.}
```

## Líneas 254–276

```latex
\subsection{Diebold--Mariano significance against persistence}

The RMSE gains of the smoothed models are not merely sampling noise. Relative to persistence, the BH-adjusted Diebold--Mariano tests (paired squared losses with the Harvey--Leybourne--Newbold correction \cite{harvey1997}) identify significant improvements in 111/119 HGB cells and 117/119 Ridge cells. SARIMA is significantly better in 44/119 cells. In contrast, STL+Ridge is significantly worse in all 119 cells. These tests make the central paradox explicit: statistically significant RMSE improvements can coexist with severe loss of predictive variance and poor event sensitivity.

\subsection{Operational consequence: exceedance behaviour}

The operational consequence of variance collapse is visible in event detection. For P75 events, mean recall is 26.9\% for HGB, 21.0\% for Ridge, and 15.6\% for SARIMA, compared with 40.0\% for persistence and 32.6\% for seasonal naive. At P90, recall falls to 7.4\%, 5.6\%, and 6.9\%, respectively. STL+Ridge achieves much higher recall (98.4\% at P75 and 87.7\% at P90), but with low precision (mean 24.2\% at P75) and high false-alarm rates. Thus, neither RMSE skill nor variance retention alone is sufficient for operational forecasting: the evaluation must jointly consider amplitude, event detection, and false alarms.

\begin{figure}[t]
  \centering
  \includegraphics[width=\linewidth]{figure_exceedance_recall.pdf}
  \caption{Mean exceedance recall across stations and horizons. Despite positive RMSE skill, HGB, Ridge, and SARIMA miss many P75 and P90 events. STL+Ridge attains high recall, but this must be interpreted together with its low precision and high false-alarm rate.}
  \label{fig:exceedance_recall}
\end{figure}

\subsection{Murphy decomposition}

The Murphy decomposition links the empirical findings to forecast verification theory \cite{murphy1988}. The smoothed models reduce error while compressing predictive variability, whereas STL+Ridge preserves or inflates variability but introduces large error components. This decomposition supports the interpretation that the main failure mode is not simple unconditional bias but a mismatch between forecast amplitude, phase, and conditional structure.

\begin{figure}[t]
  \centering
  \includegraphics[width=\linewidth]{figure_murphy_decomposition.pdf}
  \caption{Murphy decomposition of mean squared error by model. Bars show median percentage contribution of bias, conditional bias, and irreducible components; labels above bars report median MSE. The decomposition shows that variance preservation alone does not guarantee useful deterministic forecasts.}
```

## Líneas 292–306

```latex
The results set an operational paradox: the direct ML forecasters can improve upon persistence in RMSE while producing trajectories that are substantially smoother than the observations. Interpreting performance therefore requires separating baseline-relative error reduction from the extent to which forecasts preserve day-to-day variability across horizons. The following discussion connects this decoupling to the squared-error objective and clarifies what it implies for episode-sensitive use.

\section{Discussion}

\subsection{Positive skill does not imply dynamic fidelity}
Daily PM$_{10}$ forecasting exhibits a skill--fidelity trade-off: persistence-relative RMSE skill can be positive while point-forecast trajectories retain only a small fraction of observed day-to-day variability. In this study, HGB direct and Ridge direct attain positive RMSE skill in all cells and are significantly better than persistence in most cells under the BH-adjusted DM test; yet, both collapse variance in 118/119 cells (99.2\%) (Table~\ref{tab:five_model_diagnostic_summary}).

\subsection{Variance collapse is not restricted to machine learning}
Including SARIMA shows that variance collapse is not an architectural defect unique to direct ML. SARIMA retains a positive median skill (0.208) but collapses in 110/119 cells (92.4\%), indicating that the skill–fidelity tension can arise in classical statistical baselines as well as in machine-learning models when evaluated against persistence.

\subsection{Variance preservation is not sufficient for usefulness}
Seasonal naive preserves variance (0/119 collapsed cells; median $\alpha \approx 1.000$) but has a slightly negative median skill ($-0.026$) and a high median FAR (0.822). STL+Ridge preserves or inflates variance in all cells (median $\alpha = 1.399$) and shows very high exceedance recall, but its median RMSE skill is strongly negative ($-1.107$) and it exhibits high false-alarm rates (median FAR 0.896). Preserving amplitude is therefore necessary but not sufficient: variability must also be forecast-relevant and not dominated by false alarms.

\subsection{Implications for operational PM$_{10}$ forecasting}
RMSE skill, variance retention, and exceedance behaviour expose different failure modes. Positive baseline-relative RMSE skill can coexist with variance collapse and trajectory smoothing, whereas variance preservation can coexist with weak RMSE skill and high false-alarm rates. Interpreting daily PM$_{10}$ point forecasts therefore requires reading baseline-relative accuracy alongside variance retention and operational exceedance checks, rather than treating any single summary as a universal score.
```

## Líneas 317–325

```latex
The five-model comparison is diagnostic rather than exhaustive; the models are intended to reveal failure modes under a common rolling-origin protocol, not to establish a definitive leaderboard.
The model set spans two direct lag-feature ML forecasters (HGB direct, Ridge direct), a sparse classical statistical baseline (SARIMA), a decomposition-based variant (STL+Ridge), and a seasonal naive reference; other architectures, covariate-rich designs, and probabilistic forecasters may exhibit different variance-retention behaviour.
SARIMA is used as a sparse statistical baseline; its results should not be interpreted as the best attainable SARIMA performance under extensive manual specification.
Exceedance diagnostics are included as compact operational checks, not as a full event-classification benchmark.
Skill$_{VP}$ is not proposed as a general-purpose replacement for RMSE or as a
new standard verification score; it is a simple diagnostic auxiliary whose value
lies in making the skill–fidelity decoupling explicit at each horizon.
The collapse threshold $\alpha = 0.5$ is operationally motivated but not derived
from a formal loss criterion. It should be interpreted as a diagnostic convention rather than a universal physical boundary. Threshold-sensitivity results for the five-model experiment (Figure~\ref{fig:threshold_sensitivity}) support the same qualitative conclusion across reasonable perturbations around $\alpha = 0.5$.
```

## Líneas 329–331

```latex
Daily PM$_{10}$ forecasting exhibits a skill--fidelity trade-off under persistence-relative RMSE evaluation. HGB direct, Ridge direct, and SARIMA achieve positive median persistence-relative RMSE skill, but they do so while collapsing forecast variance (median $\alpha$ 0.151, 0.087, and 0.095; collapse rates 99.2\%, 99.2\%, and 92.4\%, respectively). Seasonal naive and STL+Ridge preserve or inflate variance (median $\alpha \approx 1.000$ and 1.399) but do not provide useful RMSE skill on median (median skill $-0.026$ and $-1.107$), and STL+Ridge illustrates that variance preservation can coincide with low precision and high false-alarm rates in exceedance diagnostics (Table~\ref{tab:five_model_diagnostic_summary}).

The central lesson is therefore not that one model family is universally preferable, but that baseline-relative accuracy, variance retention, and exceedance behaviour expose different failure modes. In particular, statistically significant RMSE gains (as confirmed by BH-adjusted Diebold--Mariano tests) can coexist with severe variance collapse and weak event sensitivity, while variance preservation can coexist with poor RMSE skill and high false-alarm rates. Skill$_{VP}$ is retained only as an auxiliary diagnostic to compactly summarise the joint reading of skill and variance retention, not as a universal verification score. A forecast that beats persistence in RMSE is not necessarily dynamically credible, and a forecast that preserves variance is not necessarily operationally useful.
```

## Líneas 339–343

```latex
\section*{Data Availability Statement}
Raw daily PM$_{10}$ observations were obtained from the MITECO Spanish national air-quality network portal (\url{https://www.miteco.gob.es/}) and are publicly available. The analysis code, processed per-station series, and the 595-cell aggregate diagnostic tables (variance retention, Diebold--Mariano significance, exceedance, Murphy decomposition) underlying every multi-station figure are version-controlled at \url{https://github.com/fedeg-umh-es/varret-pm10-paper} under \texttt{evidence/paper\_a/}, with SHA-256 checksums and provenance recorded in \texttt{evidence/paper\_a/manifests/provenance\_manifest.csv}. The row-level prediction set (895{,}737 rows spanning all 17 stations, 5 model families, and 7 horizons) is available as a versioned GitHub release asset of the same repository (tag \texttt{paper-a-row-level-evidence-v1}), with its SHA-256 checksum reported in \texttt{evidence/paper\_a/row\_level/predictions\_all\_stations\_manifest.md} and in the release notes. This row-level file directly supports independent recomputation of variance retention ($\alpha$), collapse, and near-ideal classification for all 595 station-model-horizon cells, and of persistence-relative RMSE skill for the four non-SARIMA model families; SARIMA's cell-level skill was computed against a wider persistence baseline (\texttt{skill\_sarima\_\{station\}.csv}) not included in this row-level release, as documented in the manifest. The Supplementary Material contains the PRISMA reporting-audit outputs and the full monitoring-station table referenced in the main text.

\section*{Acknowledgments}
The authors used a generative AI assistant for language editing and for LaTeX and reference formatting. All data processing, analysis, results, and scientific conclusions are the authors' own and were verified by the authors, who take full responsibility for the content of this paper.
```
