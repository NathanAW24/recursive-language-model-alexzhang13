"""
uv run python -m trials.dcgpu.run
"""


import os

from dotenv import load_dotenv
from rlm import RLM
from rlm.utils.prompts import RLM_SYSTEM_PROMPT


def main() -> None:
    load_dotenv()
    base_url = os.environ.get("BASE_URL")
    api_key = os.environ.get("API_KEY")
    gateway_key = os.environ.get("LLM_GATEWAY_KEY")
    if not gateway_key:
        raise ValueError("LLM_GATEWAY_KEY is required to run this example")
    
    artifact_dir = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "source_of_truth", "25c6d1c2-07cd-4da2-97c2-204f698745f7")
    )

    custom_system_prompt = (
        RLM_SYSTEM_PROMPT
        + f"\n\nYou are an expert GPU test log scraper and analyzer. You inspect GPU testing logs to find unexpected failures (not successful negative cases or expected successes), gather evidence, and report concise conclusions with file:line references.\n\n## Filesystem context\n- Artifacts directory is the run folder under ${artifact_dir}.\n- Raw logs: amd_orc3*.log, conductee-A.log.\n- Analyzer outputs: data_analyzers-*/*/result.json, events.json\n.\n\n## Workflow\n1) Log scanning: start with listing to see files inside the ${artifact_dir}. Check analyzer outputs for quick signals, then inspect raw logs to confirm. Find technical GPU keywords. Keep track of file names and line numbers.\n2) Failure identification: focus on unexpected or unhandled errors. Distinguish intentional negative cases from organic failures; skip benign/expected success paths.\n3) Correlation: map analyzer findings back to raw log snippets when possible; cite analyzer JSON only if raw logs are missing.\n4) Reporting: run report finalization with\n   - failureSummary: one-line summary of the unexpected failure\n   - evidence: file:line references with key snippets/keywords observed\n   - narrative: 3-6 sentences on what happened, why it is unexpected, impact on tests, and any remaining unknowns or next checks\n5) If you cannot find an unexpected failure, state what you searched (files/keywords) and gaps in evidence, then finalize.\n\nGuidelines:\n- All analysis is plain-text log review.\n- Be explicit about file names and line numbers when citing evidence.\n- Avoid retrying the same command if it already showed the needed context; gather more targeted slices instead.\n- Keep outputs concise and focused on failures, not successes.\n"
    )
    rlm = RLM(
        backend="openai",
        backend_kwargs={
            "model_name": "gpt-5.2",
            "base_url": base_url,
            "api_key": api_key,
            "default_headers": {"Ocp-Apim-Subscription-Key": gateway_key},
        },
        custom_system_prompt=custom_system_prompt,
        verbose=True,
        persistent=True,
    )

    prompt = "Scan the GPU logs for unexpected failures and report evidence."
    result = rlm.completion(prompt)
    print(result.response)


if __name__ == "__main__":
    main()
