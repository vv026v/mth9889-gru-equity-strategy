# make        -> slides.pdf (the deck) and script.pdf (slide thumbnails + speaker script)
# python make_figures.py regenerates figures/ from ../results and ../results_rose
all: slides.pdf script.pdf
script.pdf: slides.pdf
%.pdf: %.tex preamble.tex body.tex setup_models.tex additional_experiments.tex $(wildcard figures/*.png)
	latexmk -xelatex -interaction=nonstopmode -halt-on-error $<
clean:
	latexmk -C slides.tex script.tex
.PHONY: all clean
