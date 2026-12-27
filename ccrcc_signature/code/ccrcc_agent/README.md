# ccrcc-agent

One LangChain agent that turns a ranked statistics table into a ccRCC gene panel, with literature evidence
per gene and a groundedness check in plain code. Three arms (A1, A2, A3) share one first pass and differ
only in how the evidence recall is spent. Pilot: K = 20, band = ranks 1 to 35, recall cap = 15 genes.

    pip install -e .
    ccrcc-agent build-stats --deg deg_up_lfc1.csv --expr TCGA-KIRC.star_counts.tsv.gz --split split.csv \
        --hallmark h.gmt --reactome r.gmt --out data/stats_table.csv
    # naive run on a Groq key (key saved in a private file; its path goes in LLM_KEY_FILE)
    set LLM_BACKEND=groq & set GROQ_MODEL=<model> & set LLM_KEY_FILE=<path>
    ccrcc-agent naive --stats data/stats_table.csv --out runs/naive1 --mode no_lit
    ccrcc-agent build-index --xml corpus/xml --index data/chroma --stats data/stats_table.csv
    ccrcc-agent naive --stats data/stats_table.csv --index data/chroma --out runs/naive_lit --mode lit
    ccrcc-agent pilot --stats data/stats_table.csv --index data/chroma --out runs/pilot1
    ccrcc-agent audit --out runs/pilot1
    ccrcc-agent report --out runs/pilot1

Before the run: approve the eight criteria in `config.py`, the disagreement test in `agent/rules.py`,
the groundedness line, and the useful difference. Test with `pytest -q`.
