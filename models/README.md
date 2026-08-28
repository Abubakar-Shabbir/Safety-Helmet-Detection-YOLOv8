# models/

`best.pt` is the trained YOLOv8n checkpoint used for evaluation, inference,
and the Streamlit demo. It's produced automatically — never placed here by
hand.

`notebooks/training_notebook.ipynb` trains the model and, immediately after
training, copies the resulting checkpoint from
`outputs/training_results/<run_name>/weights/best.pt` to `models/best.pt`
(see the notebook's "Model Training" section). `scripts/train.py` +
`scripts/evaluate.py` do the same if you run the pipeline from the command
line instead of the notebook.

Re-running the notebook (e.g. after the manual annotation review in
`README.md` §6 is complete, or to try a different config) overwrites this
file with the new checkpoint — nothing else in the repo needs to be edited
by hand for that to take effect, since `scripts/evaluate.py`,
`scripts/inference.py`, and `demo/app.py` all load `models/best.pt` by path.
