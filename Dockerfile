# Python stages of the fMRI pipeline (connectivity, QC, subject management).
# fMRIPrep, Singularity/Apptainer, FreeSurfer and the FreeSurfer license are not
# included; see the "Container" section of the README.
FROM python:3.11.9-slim-bookworm

WORKDIR /opt/fmri

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY *.py *.sh ./

CMD ["python", "run_connectivity.py", "--help"]
