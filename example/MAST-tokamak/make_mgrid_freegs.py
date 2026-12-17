# MAST equilibrium solved with FreeGS and written as an axisymmetric mgrid file.
# Needs: pip install freegs netCDF4

import os

import numpy as np
import netCDF4
import freegs

NR, NZ, NPHI = 129, 129, 4
RMIN, RMAX, ZMIN, ZMAX = 0.1, 2.0, -2.0, 2.0
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mgrid_freegs.nc")

tokamak = freegs.machine.MAST()
eq = freegs.Equilibrium(tokamak=tokamak, Rmin=0.1, Rmax=2.0, Zmin=-2.0, Zmax=2.0, nx=65, ny=65)
profiles = freegs.jtor.ConstrainPaxisIp(eq, 3e3, 7e5, 0.4)
xpoints = [(0.7, -1.1), (0.7, 1.1)]
isoflux = [(0.7, -1.1, 1.45, 0.0), (0.7, 1.1, 1.45, 0.0)]
constrain = freegs.control.constrain(xpoints=xpoints, isoflux=isoflux, gamma=1e-12)
freegs.solve(eq, profiles, constrain)

print("plasma current: %.6e A" % eq.plasmaCurrent())
tokamak.printCurrents()
Rax, Zax, _ = eq.magneticAxis()
print("magnetic axis: R = %.6f m, Z = %.6f m" % (Rax, Zax))

R = np.linspace(RMIN, RMAX, NR)
Z = np.linspace(ZMIN, ZMAX, NZ)
RR, ZZ = np.meshgrid(R, Z)
br = eq.Br(RR, ZZ)
bz = eq.Bz(RR, ZZ)
bt = eq.Btor(RR, ZZ)

with netCDF4.Dataset(OUT, "w") as d:
    d.createDimension("stringsize", 30)
    d.createDimension("external_coil_groups", 1)
    d.createDimension("dim_00001", 1)
    d.createDimension("external_coils", 1)
    d.createDimension("rad", NR)
    d.createDimension("zee", NZ)
    d.createDimension("phi", NPHI)
    for name, val in (("ir", NR), ("jz", NZ), ("kp", NPHI), ("nfp", 1), ("nextcur", 1)):
        d.createVariable(name, "i4")[...] = val
    for name, val in (("rmin", RMIN), ("zmin", ZMIN), ("rmax", RMAX), ("zmax", ZMAX)):
        d.createVariable(name, "f8")[...] = val
    cg = d.createVariable("coil_group", "S1", ("external_coil_groups", "stringsize"))
    cg[0, :] = netCDF4.stringtochar(np.array(["TOTAL".ljust(30)], "S30"))[0]
    d.createVariable("mgrid_mode", "S1", ("dim_00001",))[0] = b"T"
    d.createVariable("raw_coil_cur", "f8", ("external_coils",))[0] = 1.0
    for name, a in (("br_001", br), ("bp_001", bt), ("bz_001", bz)):
        d.createVariable(name, "f8", ("phi", "zee", "rad"))[:] = np.repeat(a[None, :, :], NPHI, axis=0)

print("wrote %s: %dx%d (R, Z), %d identical phi planes; B_R, B_Z, B_tor from the FreeGS equilibrium" % (OUT, NR, NZ, NPHI))
