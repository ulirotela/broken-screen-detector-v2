import os
from dotenv import load_dotenv
from roboflow import Roboflow

load_dotenv()

rf = Roboflow(api_key=os.environ["ROBOFLOW_API_KEY"])
project = rf.workspace("datacluster-labs-agryi").project("mobile-phone-dataset")
version = project.version(2)
dataset = version.download("coco", location="data/roboflow")
