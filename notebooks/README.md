# Colab

- **`mpr_colab.ipynb`: the MPR main experiment end to end.** It builds the indexes, freezes the
  splits, pins model revisions, runs smoke tests, runs the four conditions (IRCoT/ReAct with and
  without Gemma verification) and scores them. Open it in Colab with a GPU runtime (L4 or A100
  recommended), set the options in the first cell, and run all cells. After a disconnect, run all
  cells again with the same `RUN_ID`: finished work is skipped.
- `starter.ipynb`: only checks that the repository is cloned.

Use a personal copy of each notebook. Put `HF_TOKEN` and, for the private repository, `GH_TOKEN` in
Colab Secrets; never paste tokens into cells. Save run artifacts to shared Drive, using a unique run ID.
