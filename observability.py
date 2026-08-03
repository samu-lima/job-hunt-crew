from dotenv import load_dotenv
load_dotenv()

import os
from langfuse import Langfuse, observe

langfuse_client = Langfuse(
    public_key=os.environ["LANGFUSE_PUBLIC_KEY"],
    secret_key=os.environ["LANGFUSE_SECRET_KEY"],
    host="https://cloud.langfuse.com"
)
