import uproot

PEDROOT = "RootFiles/pedsubped.root"
DATAROOT = "RootFiles/datasubped.root"

pedfile = uproot.open(PEDROOT)
datafile = uproot.open(DATAROOT)


