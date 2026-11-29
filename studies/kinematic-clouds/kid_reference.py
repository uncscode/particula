"""Regenerate compact KiD-A profiles and staggered reference samples.

Pass a checkout of Adehill/KiD-A at dcaf19a592942e7858c6f47fdba3591590e2c532
and an output directory. gfortran compiles the original routines in an
isolated harness. Only diagnosed, non-prognostic forcing is requested.
"""

import argparse
import os
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np

CASES = {
    "column": (101, 1, 120, 3000, 1),
    "cumulus": (601, 180, 60, 3000, 9000),
    "stratocumulus": (650, 60, 61, 1525, 1500),
    "squall": (605, 320, 48, 12000, 240000),
}
SETUP = {
    "column": "call set_RICO_profile(depth)",
    "cumulus": """
call set_2D_Cu_thermo_field(depth,width)
call set_2D_Cu_wind_field(1._wp, depth,width,36)
""",
    "stratocumulus": """
call set_WMO_Case1_thermo_field(depth,width)
call set_WMO_Case1_wind_field(.25_wp,depth,width,18,600._wp)
""",
    "squall": """
call set_gate_thermo_profile(depth,width)
call set_squall(a1,a2,a3,q,shear,z1,z2,z3,x1,x2,xc1,xc2,2)
""",
}


def routine(source, name):
    """Take an unchanged subroutine/function body from the pinned release."""
    match = re.search(
        rf"^ *(?:integer +function|subroutine) +{name}\b.*?"
        rf"^ *end (?:function|subroutine) +{name}\s*$",
        source,
        re.I | re.M | re.S,
    )
    if not match:
        raise ValueError(name)
    return match.group()


def build_case(src, name, out):
    """Extract source-level sounding and primitive (pre-interpolation) faces."""
    icase, nx, nz, depth, width = CASES[name]

    def code(filename, names):
        s = (src / filename).read_text()
        return "\n".join(routine(s, part) for part in names.split())

    procs = [
        code(
            "interpolation.f90",
            "interval interpolate interpolate_x smooth1D make_wgrid make_vgrid",
        ),
        code("test_cases.f90", "z2exner set_RICO_profile"),
        code("derived_fields.f90", "calc_derived_fields"),
        code(
            "test_cases_2d.f90",
            "set_2D_Cu_thermo_field set_WMO_Case1_thermo_field "
            "set_gate_thermo_profile set_2D_Cu_wind_field "
            "set_WMO_Case1_wind_field set_squall",
        ),
    ]
    # Sample the source's staggered mass streamfunction before it takes
    # differences. Each case uses different array bounds and coordinates.
    for tag, sample in [
        (
            "!  rho*ux velocity:",
            """
       if (itime==1 .or. itime==16 .or. itime==25) then
         do i=2,nx-1,11
           do k=2,nz-1,7
             write(33,*) time_in(itime),xp(i),zp(k),phi(i,k)
           enddo
         enddo
       endif
""",
        ),
        (
            "!  rho*ux velocity",
            """
       if (itime==3) then
         do i=2,nx-1,9
           do k=2,nz-1,7
             write(33,*) time_in(itime),xp(i),zp(k),phi(i,k)
           enddo
         enddo
       endif
""",
        ),
    ]:
        where = procs[-1].index(
            tag,
            procs[-1].index(
                "subroutine set_2D_Cu_wind_field"
                if tag.endswith(":")
                else "subroutine set_WMO_Case1_wind_field"
            ),
        )
        procs[-1] = procs[-1][:where] + sample + procs[-1][where:]
    where = procs[-1].index(
        "!  rho*ux velocity", procs[-1].index("subroutine set_squall")
    )
    procs[-1] = (
        procs[-1][:where]
        + """
    do i=2,nx-1,11
      do k=2,nz-1,3
        write(33,*) 0._wp,xp(i),zp(k),phi(i,k)
      enddo
    enddo
"""
        + procs[-1][where:]
    )
    harness = f"""
module harness
use physconst, only: wp, g, cp, ru=>r, r_on_cp, p0, pi
implicit none
integer,parameter:: nx={nx},nz={nz},icase={icase}
integer :: i,j,k,itime
logical,parameter::l_cu_cold=.false.,l_fix_theta=.true.,l_constant_density=icase==101
real(wp),parameter:: dt=1._wp,width={width}._wp,depth={depth}._wp,maxT=3600._wp
real(wp):: z(nz),z_half(nz),x(0:nx+1),x_half(0:nx+1),rho(nz),rho_half(nz)
real(wp):: dz(nz),dz_half(nz),dx(0:nx+1),dx_half(0:nx+1)
real(wp):: theta(nz,0:nx+1),qv(nz,0:nx+1),exner(nz,0:nx+1)
real(wp):: TdegK(nz,0:nx+1),pmb(nz,0:nx+1),theta_ref(nz),p_surf
real(wp):: v_t(nz,0:nx+1,36),w_t(nz,0:nx+1,36),time_in(36)
real(wp):: v_t_half(nz,0:nx+1,36),w_t_half(nz,0:nx+1,36)
real(wp),allocatable :: pHeight(:),pTheta(:),pqv(:),theta_1d(:),qv_1d(:)
contains
real(wp) function qsaturation(a,b)
real(wp)::a,b
stop "cold option is not used"
end function
subroutine wind_chk(a,b)
! Original wind_chk writes diagnostics only; all wind modifications are
! commented out at the pinned revision.
real(wp)::a(:,:), b(:,:)
end subroutine
{chr(10).join(procs)}
end module
program export
use harness
implicit none
real(wp)::a1=10._wp,a2=1.3_wp,a3=1.5_wp,q=4._wp,shear=.1e-3_wp,z1=11000.,z2=4000.,z3=500.
real(wp)::x1=10000.,x2=40000.,xc1=40000.,xc2=120000.
open(33,file='points')
{SETUP[name]}
open(34,file='profile')
do k=1,nz
 write(34,*) z(k),tdegK(k,1),pmb(k,1)*100._wp,qv(k,1),rho(k)
enddo
end program
"""
    with tempfile.TemporaryDirectory() as temp:
        tmp = Path(temp)
        (tmp / "reference.f90").write_text(harness)
        subprocess.run(  # noqa: S603 - compiles the pinned Fortran
            [
                os.environ.get("FC", "gfortran"),
                "-ffree-line-length-none",
                "-O0",
                str(src / "typeKind.f90"),
                str(src / "physconst.f90"),
                "reference.f90",
                "-o",
                "extract",
            ],
            cwd=tmp,
            check=True,
        )
        subprocess.run(  # noqa: S603 - compiles the pinned Fortran
            [tmp / "extract"], cwd=tmp, check=True, stdout=subprocess.DEVNULL
        )
        np.savetxt(
            out / f"{name}_profile.csv",
            np.loadtxt(tmp / "profile"),
            delimiter=",",
            fmt="%.16g",
            header="z_m,temperature_K,pressure_Pa,vapor_kg_kg,density_kg_m3",
            comments="",
        )
        if name != "column":
            np.savetxt(
                out / f"{name}_corners.csv",
                np.loadtxt(tmp / "points"),
                delimiter=",",
                fmt="%.16g",
                header="time_s,x_m,z_m,psi_kg_m_s",
                comments="",
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkout", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for case in CASES:
        build_case(args.checkout.resolve() / "src", case, args.output.resolve())
