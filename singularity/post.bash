# Fail fast
set -o errexit
export PATH=/opt/mamba/bin:$PATH && \
export mamba_prefix=/opt/mamba
__conda_setup="$('/opt/mamba/bin/conda' 'shell.bash' 'hook' 2> /dev/null)"
if [ $? -eq 0 ]; then
    eval "$__conda_setup"
else
    if [ -f "/opt/mamba/etc/profile.d/conda.sh" ]; then
        . "/opt/mamba/etc/profile.d/conda.sh"
    else
        export PATH="/opt/mamba/bin:$PATH"
    fi
fi
# Exact environment (reproducible build, 2026-11-14). env.yml remains the readable
# list of the dependencies. But the environment is created from the locks read from the
# container.sif of 06/11/2026:
#  - conda: lock/conda-explicit.txt, i.e. exact URL and build of each package
#    (@EXPLICIT, no dependency resolution);
#  - pip: lock/pip.txt, exact versions, --no-deps, so that pip does not pull in
#    anything else.
conda create -y -n PhysiBench --file /opt/physibench_lock/conda-explicit.txt
conda activate PhysiBench
pip install --no-cache-dir --no-deps -r /opt/physibench_lock/pip.txt
# Check: the environment must match the locks, otherwise the build fails.
conda list -n PhysiBench --explicit | grep '^http' | LC_ALL=C sort > /tmp/conda.now
grep '^http' /opt/physibench_lock/conda-explicit.txt | LC_ALL=C sort | diff - /tmp/conda.now || { echo "FATAL: conda packages differ from lock/conda-explicit.txt"; exit 1; }
python -m pip freeze | grep '==' | LC_ALL=C sort > /tmp/pip.now
diff /opt/physibench_lock/pip.txt /tmp/pip.now || { echo "FATAL: pip packages differ from lock/pip.txt"; exit 1; }
rm -f /tmp/conda.now /tmp/pip.now