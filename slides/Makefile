# make        -> slides.pdf (the deck)
# python make_figures.py regenerates figures/ from ../results and ../results_ablation_risk
all: slides.pdf
%.pdf: %.tex preamble.tex body.tex setup_models.tex additional_experiments.tex $(wildcard figures/*.png)
	latexmk -xelatex -interaction=nonstopmode -halt-on-error $<
clean:
	latexmk -C slides.tex
.PHONY: all clean
