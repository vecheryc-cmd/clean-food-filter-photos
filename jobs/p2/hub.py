"""One commit for several files, and patience: Hugging Face allows 128 commits an hour per account (shared by all our jobs)."""
import os, time
from huggingface_hub import HfApi, CommitOperationAdd
api = HfApi(token=os.environ.get("HF_TOKEN")); PEND = {}
def put(files, repo, msg, wait=0):
    """files {path in repo: bytes or local path}; kept and sent with the next call when the hub says 'too many commits'"""
    PEND.update(files); t = time.time()
    while PEND:
        try: api.create_commit(repo, repo_type="dataset", operations=[CommitOperationAdd(k, v) for k, v in PEND.items()], commit_message=msg); PEND.clear(); return True
        except Exception as e:
            print("commit not taken:", repr(e)[:160], flush=True)
            if time.time() - t > wait * 60: return False
            time.sleep(90)
    return True
