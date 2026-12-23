# OptGraph

The code in this toolbox implements "OptGraph: Large Language Models Enhanced Evolutionary Optimization Via Graph Retrieval-Augmented Generation" by <i>X. Xiu, J. Li, H. Chen, W. Liu</i>.
![alt text](./framework.png)


OptGraph uses large language models to turn natural-language optimization problems into mathematical formulations and executable solver code. It includes graph-based retrieval, solver execution, and validation-guided repair.

## Quick start

Install the dependencies with Python 3.10 or later.

```powershell
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Set your model API credentials in `.env`. Prepare an input CSV with a `Query` column and add a `Label` column if you want to score the outputs. Run the commands below from the project directory.

```powershell
python GraphRAGConstruction/build_or_benchmark_graphrag.py --output-dir local_assets
$env:GRAPH_RAG_FILE_PATH = "local_assets/or_benchmark_graphrag.json"
$env:RAG_FILE_PATH = "local_assets/OR_Benchmark_ModelingPattern_RAG.csv"
$env:DATASET_PATH = "path/to/problems.csv"
python WorkFlow.py --check-inputs
python WorkFlow.py
```

The input check runs locally without API calls. You can supply an existing graph and knowledge cards through the same environment variables. Set `OPTGRAPH_ONLINE_UPDATE=1` to enable graph updates during a run.

Use `python evaluate_result.py --help` for scoring. The `experiments` directory includes the no-retrieval and vector-retrieval workflows.

Run the workflow in an isolated environment because it executes model-generated Python.



### Citation
Please give credits to this paper if this code is useful and helpful for your research.



### Acknowledgement
Please contact J. Li for more details.

