# MJCET Major Project Phase-2 Report Build Guide

This directory contains a complete LaTeX project for the Major Project Phase-2 report. The main file is `report.tex`, and all chapters, front matter, appendices, TikZ diagrams, and bibliography are already connected.

## Overleaf compilation (recommended for students)

Create a free account at https://www.overleaf.com if you do not already have one. In the Overleaf dashboard, choose **New Project** and then **Upload Project**. Zip the entire `report/` directory from this repository and upload that zip file. After upload, open the project and go to **Menu → Settings**. Set the main document to `report.tex`. Set the compiler to **pdfLaTeX** and use TeX Live 2023 or later. Click **Recompile** twice. The first pass builds auxiliary files and the second pass resolves references and figure/table numbering. Download the final PDF using **Download PDF**. Overleaf installs required LaTeX packages automatically.

## Local compilation (Windows / macOS / Linux)

You can compile locally with either TeX Live (all platforms) or MiKTeX (Windows).

On Windows, install MiKTeX from https://miktex.org. Open Command Prompt in the `report/` folder and run `pdflatex report.tex`, then `biber report`, then `pdflatex report.tex` twice.

On macOS, install MacTeX from https://tug.org/mactex. Open Terminal in the `report/` folder and run `pdflatex report.tex`, then `biber report`, then `pdflatex report.tex` twice.

On Ubuntu or Debian Linux, install prerequisites with `sudo apt install texlive-full biber`. Open a terminal in `report/` and run `pdflatex report.tex`, then `biber report`, then `pdflatex report.tex` twice.

If `latexmk` is installed, you can use a one-line build command: `latexmk -pdf report.tex`. This automatically runs the required passes.

## GitHub Actions cloud build

A workflow at `.github/workflows/build-report.yml` compiles the PDF automatically for every push to `main` that changes `report/**` (and also supports manual dispatch). After the workflow finishes, download the PDF from the **Actions** tab by opening the latest run and checking the **Artifacts** section for `report-pdf`. The same PDF is also published to the **Releases** page under the `report-latest` tag.

You can monitor workflow status directly in GitHub Actions, and if you add a badge in the repository README you can quickly see pass/fail state at a glance.

## Before submitting

1. Replace all `[Student Name N]`, `[Roll Number N]`, and `[Major Project Guide Name]` placeholders.
2. Obtain Internal Guide, Head, and External Guide signatures on the printed certificate.
3. Replace the screenshot placeholders in Chapter 11 with actual dashboard screenshots once available.
4. Run the executable code in the repository and verify the numbers cited in Table 9.1 against real results before final submission.
5. Review the report with the Internal Guide and the Project Coordinator before printing the hard-cover copy, per the departmental guideline.
