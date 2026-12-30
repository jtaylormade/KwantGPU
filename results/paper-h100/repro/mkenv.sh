D=/scratch/zt1/project/cmtc/user/jrtaylo/jacob/kwantgpu-h100
export MAMBA_ROOT_PREFIX=$D/kwgpu-mm
chmod +x $D/micromamba
rm -rf $D/cenv
$D/micromamba create -y --offline -p $D/cenv -f $D/cenv.yml 2>&1 | tail -8
$D/cenv/bin/python -c "import kwant,numpy,scipy;print(kwant.__version__,numpy.__version__,scipy.__version__)"
$D/cenv/bin/python -c "import mumps;print(mumps.__file__)"
$D/cenv/bin/python -c "import kwant.solvers.default as d;print(d.smatrix.__self__)"
echo MKENV_DONE
