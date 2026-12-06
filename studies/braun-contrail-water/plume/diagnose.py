# %%
"""Identify two physically distinct plume histories yielding the same optical diameter."""
from pathlib import Path
import csv
import time
import json
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from study import (OUT, PRESSURE,RV,LS,RHO,COUNT,FUEL_WATER,ice_pressure,liquid_pressure,
                   dry_ratio,emitter_dry_mass,diameter,save,oracle)
from transfer import inputs, moments

COUNTS = {"two_class_adaptive": 0, "threshold_adaptive": 0}

def evolve(large,h,rh,alpha,age=15.,seed_water=FUEL_WATER,n=COUNT,initial_frozen=1.,start=.12):
    # Dry air and tracer flow always stay at the original settings, including
    # the reduced-water experiment. Both classes get the same fractional cut.
    y_small,y_large,p,*_=inputs(large,h,age,rh)
    weights=np.array([1-p,p])
    y0=np.array([y_small,y_large])*(initial_frozen*seed_water/FUEL_WATER*COUNT/n)**(2/3)
    m0=emitter_dry_mass()
    temp_ambient=230.5
    qamb=dry_ratio(ice_pressure(temp_ambient)*rh)
    def rhs(t,y):
        r_um=np.sqrt(np.maximum(0.,y))
        mass=n*np.dot(weights,r_um**3)*4*np.pi/3*RHO*1e-18
        f=109752/815000*(100*t+.20)**-1.23
        dry=m0/f
        temp=temp_ambient+(321.-temp_ambient)*f+LS/1005*mass/dry
        es=ice_pressure(temp)
        vapor=seed_water+(dry-m0)*qamb-mass
        q=vapor/dry
        s=PRESSURE*q/(.62198+q)/es-1
        dv=2.11e-5*101325/PRESSURE*(temp/273.15)**1.94
        kn=3*dv/(np.sqrt(8*RV*temp/np.pi)*np.maximum(r_um,.001)*1e-6)
        beta=1. if alpha==0 else (1+kn)/(1+(4/(3*alpha)+.377)*kn+4/(3*alpha)*kn**2)
        resistance=RV*temp/(dv*es*beta) + LS/(.0205*temp)*(LS/(RV*temp)-1)
        return np.where(y>0,2e12*s/(RHO*resistance),0.)
    COUNTS["two_class_adaptive"]+=1
    sol=solve_ivp(rhs,(start,age),y0,rtol=5e-9,atol=1e-10)
    assert sol.success
    ds,dl=2*np.sqrt(np.maximum(0,sol.y[:,-1]))
    d30,d32,tm=moments(p,ds,dl)
    mass=n*np.pi*RHO/6*1e-18*d30**3
    return dict(D30=d30,D32=d32,mass=mass,small=ds,large=dl,tail=p,
                tail_mass=tm,min_small=2*np.sqrt(max(0,sol.y[0].min())))

def crossings():
    rows=[]
    transfer_rows=list(csv.DictReader((OUT/'size-transfer.csv').open()))
    for large in [6.,10.,20.,30.]:
        for alpha in [0.,1.,.3]:
            # Calibrate the starting tail share once to the dry reference.
            h=brentq(lambda h:evolve(large,h,1.,alpha)['D32']-4.,.4,.96,xtol=1e-8)
            reference=evolve(large,h,1.,alpha)
            dry_gpu=next(r for r in transfer_rows if float(r['tail_initial_um'])==large and float(r['age_s'])==15 and float(r['RHi'])==1)
            if alpha==0:
                crosscheck=evolve(large,float(dry_gpu['tail_initial_mass_fraction']),1.,alpha)
                assert abs(crosscheck['D32']-float(dry_gpu['D32_um']))<.003
            wet=evolve(large,h,1.03,alpha)
            assert wet['D32']<4. and wet['mass']>reference['mass']
            high=brentq(lambda rh:evolve(large,h,rh,alpha)['D32']-4.,1.03,2.4,xtol=1.e-8)
            cases=[('saturated',1.),('central',1.03),('second root',high)]
            for name,rh in cases:
                r=evolve(large,h,rh,alpha)
                assert r['min_small']>=.5
                rows.append(dict(large_initial_um=large,alpha=alpha,scenario=name,
                                 initial_tail_mass_fraction=h,RHi=rh,**r))
    return rows

def engine():
    # Hydrocarbon stoichiometry CH_y -> CO2 + y/2 H2O. All measured CO2 excess
    # assigned to that engine for a generous inventory. Engine sensible heat
    # varies from zero to release of 650 kJ per mole of excess CO2 into sampled air.
    matched=OUT.parent/'tracer'/'matched-windows.csv'
    data=list(csv.DictReader(matched.open()))
    rows=[]
    for a in data:
        if a['window']!='passage' or a['spectrum']=='off-plume control': continue
        n2o,co2,t,rh=(float(a[k]) for k in ['n2o_ppb','co2_ppm','temp_K','ambient_rhi_pct'])
        sat=ice_pressure(t)/PRESSURE*1e6
        tagged=n2o*.001*(.365*liquid_pressure(321.)/PRESSURE*1e6)/815.
        for h_c in [1.8,2.,2.2]:
            for heat in [0.,325000.,650000.]:
                engine=co2*h_c/2
                dt=heat*co2*1e-6/29.1
                new_sat=ice_pressure(t+dt)/PRESSURE*1.e6
                excess=sat*rh/100-new_sat+engine
                rows.append(dict(spectrum=a['spectrum'],H_per_C=h_c,heat_J_per_mol_CO2=heat,
                    ambient_vapor_minus_saturation_ppm=sat*(rh/100-1),engine_water_ppm=engine,
                    emulator_water_ppm=tagged,warming_K=dt,net_above_saturation_ppm=excess,
                    required_ambient_RHi_percent=100*(new_sat-engine)/sat))
    save('engine.csv',rows)

def thresholds():
    rows=[]
    for x in [400.,1500.]:
        for T in [229.5,230.5,231.5]:
            for eff in [.3,1.]:
                for scale in [.1,.3,1.]:
                    def final(rh):
                        a=[T,rh,scale,eff,COUNT,0,emitter_dry_mass(),321.,ice_pressure(T),
                           (diameter(COUNT)/2)**2,x/100]
                        COUNTS["threshold_adaptive"]+=1
                        return oracle(a)
                    rh=brentq(lambda rh:final(rh)-4.,1.001,5.)
                    rows.append(dict(distance_m=x,T_K=T,uptake_scale=eff,
                       tracer_fraction_of_centerline=scale,required_RHi_percent=100*rh))
    save('thresholds.csv',rows)

def water_control(rows):
    # Reuse the 10 µm, alpha=1 input spectrum and frozen-number assumption.
    h=next(r['initial_tail_mass_fraction'] for r in rows if r['large_initial_um']==10. and r['alpha']==1.)
    out=[]
    for rh in [1.,1.03,1.12]:
        for age in [.5,4.,15.]:
            for cut,nfrac in [(1.,1.),(.5,1.),(.5,.5)]:
                r=evolve(10,h,rh,1.,age,seed_water=FUEL_WATER*cut,n=COUNT*nfrac)
                out.append(dict(RHi=rh,age_s=age,emitted_water_fraction=cut,number_fraction=nfrac,**r))
    save('water-control.csv',out)

if __name__=='__main__':
    clock_start=time.perf_counter()
    rows=crossings()
    save('paired-spectra.csv',rows)
    engine()
    thresholds()
    water_control(rows)
    h=next(r['initial_tail_mass_fraction'] for r in rows if r['large_initial_um']==10. and r['alpha']==1.)
    start_rows=[]
    for start in [.06,.12,.30,.50]:
        for frozen in [.25,.50,.75,1.]:
            for rh in [1.,1.03,1.1235468674]:
                result=evolve(10.,h,rh,1.,initial_frozen=frozen,start=start)
                start_rows.append(dict(freeze_distance_m=start*100,initial_frozen_fraction=frozen,RHi=rh,**result))
    save('freeze-up.csv',start_rows)
    (OUT/'diagnostic-counts.json').write_text(json.dumps(COUNTS,indent=2)+'\n')
    print('Completed paired population, emission, stoichiometry and threshold checks in',time.perf_counter()-clock_start,'s.')
