// One independent thermodynamic parcel per block and one dry size per thread.
// Build as CUDA, or compile as C++ with OpenMP for the independent CPU backend.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#define FN __host__ __device__ inline
#else
#define FN inline
#endif

constexpr int NINPUT=15, NOUT=18, NAGES=4, STRIDE=5, MAXBIN=256;
constexpr double P=40000, RD=287.05, RV=461.52, EPS=RD/RV, CPD=1005, CPV=1850;
constexpr double CPL=4180, CPI=2100, LV=2.5008e6, LF=333550, TREF=273.15;
constexpr double SOURCE_WATER=8.938, RHOI=917, RHOL=1000;
constexpr double C=4.18879020478639098e-18; // radius cubed in um^3 to m^3
struct Environment {double dry, water, temp, vapor, energy, volume, sw, si, esw, esi, gl, gi, meanpath, awice, kelvin, kelvini;};
struct Seed {double dry, dry3, number, water, unfrozen; double icew[NAGES], frozen[NAGES];};
FN double cube(double x){return x*x*x;}
FN double ice_pressure(double t){return exp(9.550426-5723.265/t+3.53068*log(t)-.00728332*t);}
FN double water_pressure(double t){return exp(54.842763-6763.22/t-4.210*log(t)+.000367*t+tanh(.0415*(t-218.8))*(53.878-1331.22/t-9.44523*log(t)+.014025*t));}
FN double ratio(double p){return EPS*p/(P-p);}
struct Source {double dry, volume, amb_q, amb_t, ex_t, h0, ha, release, scale, age, distance, speed, early_q, early_h, switch_x, core_length;};
FN Source source(const double *p){
    Source s; s.amb_t=p[0]; s.ex_t=p[6]; s.scale=p[3]; s.age=p[4]; s.distance=p[5];
    s.dry=SOURCE_WATER/ratio(p[7]*water_pressure(s.ex_t)); s.volume=(RD*s.dry+RV*SOURCE_WATER)*s.ex_t/P;
    s.amb_q=ratio(p[1]*ice_pressure(s.amb_t));
    s.h0=(CPD*s.dry+CPV*SOURCE_WATER)*(s.ex_t-TREF)+LV*SOURCE_WATER;
    s.ha=(CPD+CPV*s.amb_q)*(s.amb_t-TREF)+LV*s.amb_q;
    s.release=P*s.volume/(8.314462618*s.ex_t)*.000815*.0440128; // kg N2O per source unit
    s.speed=s.distance/s.age;s.early_q=ratio(p[12]*ice_pressure(s.amb_t));
    s.early_h=(CPD+CPV*s.early_q)*(s.amb_t-TREF)+LV*s.early_q;
    s.switch_x=p[13]*s.distance;s.core_length=p[14];return s;
}
FN double dry_mass(const Source& s,double x){
    const double x0=pow(109752./815000.*s.scale,1./1.23);
    const double effective=s.core_length>0.?x+s.core_length*expm1(-x/s.core_length):x;
    return s.dry*pow(1.+effective/x0,1.23);
}
FN Environment environment(const Source& s, double time, double liquid, double ice){
    Environment e;
    // Use the authors' published far-field tracer fit at x >> x0; regularize at release.
    e.dry=dry_mass(s,s.speed*time);
    double early=s.switch_x>0.?fmin(dry_mass(s,s.switch_x),e.dry)-s.dry:0.;
    double late=e.dry-s.dry-early;
    e.water=SOURCE_WATER+early*s.early_q+late*s.amb_q;
    e.energy=s.h0+early*s.early_h+late*s.ha;
    e.vapor=e.water-liquid-ice;
    e.temp=TREF+(e.energy-LV*e.vapor+LF*ice)/(CPD*e.dry+CPV*e.vapor+CPL*liquid+CPI*ice);
    e.volume=(RD*e.dry+RV*e.vapor)*e.temp/P;
    const double pressure=e.vapor*RV*e.temp/e.volume;
    e.esw=water_pressure(e.temp);e.esi=ice_pressure(e.temp);e.sw=pressure/e.esw;e.si=pressure/e.esi;
    const double diff=2.11e-5*101325./P*pow(e.temp/273.15,1.94);
    const double thermal=.024*(e.temp/273.15);
    const double ls=LV+LF+(CPV-CPI)*(e.temp-TREF),lv=LV+(CPV-CPL)*(e.temp-TREF);
    e.gl=2.e12/(RHOL*(RV*e.temp/(diff*e.esw)+lv/(thermal*e.temp)*(lv/(RV*e.temp)-1.)));
    e.gi=2.e12/(RHOI*(RV*e.temp/(diff*e.esi)+ls/(thermal*e.temp)*(ls/(RV*e.temp)-1.)));
    e.meanpath=3.e6*diff/sqrt(8.*RV*e.temp/3.141592653589793);
    e.awice=e.esi/e.esw;e.kelvin=2.e6*.075/(RHOL*RV*e.temp);e.kelvini=2.e6*.109/(RHOI*RV*e.temp);
    return e;
}
FN double beta(double r,double l,double alpha){
    const double kn=l/r; return (1.+kn)/(1.+(4./(3.*alpha)+.377)*kn+4./(3.*alpha)*kn*kn);
}
FN double liquid_saturation(double r,double rd3,double k,double A){
    const double w=fmax(0.,cube(r)-rd3); return w/(w+k*rd3)*exp(A/r);
}
FN void grow(Seed &s, const Environment& e, double k, double alpha, double dt, double t){
    // w is liquid-equivalent water volume in radius-cubed units per particle.
    // All ice volume calculations include the dry nucleus in diameter but not water mass.
    const double oldw=s.water;
    if(s.unfrozen>1.e-14){
        double r=cbrt(s.dry3+oldw);
        const double eq=liquid_saturation(r,s.dry3,k,e.kelvin);
        double rnew=sqrt(fmax(s.dry*s.dry,r*r+e.gl*beta(r,e.meanpath,alpha)*(e.sw-eq)*dt));
        // Bound overshoot across a stable kappa-Kohler equilibrium (one explicit step
        // can otherwise repeatedly overshoot a nanometre haze droplet in dry air).
        if((liquid_saturation(rnew,s.dry3,k,e.kelvin)-e.sw)*(eq-e.sw)<0.){
            double start=r,end=rnew;
            for(int j=0;j<10;j++){
                double m=.5*(start+end);
                if((liquid_saturation(m,s.dry3,k,e.kelvin)-e.sw)*(eq-e.sw)>0.) start=m;
                else end=m;
            }
            rnew=.5*(start+end);
        }
        s.water=fmax(0.,cube(rnew)-s.dry3);
    }
    for(int a=0;a<NAGES;a++){
        if(s.frozen[a]<=0.) continue;
        double r=cbrt(s.dry3+s.icew[a]*(RHOL/RHOI));
        double rn=sqrt(fmax(s.dry*s.dry,r*r+e.gi*beta(r,e.meanpath,alpha)*(e.si-exp(e.kelvini/r))*dt));
        s.icew[a]=fmax(0.,(cube(rn)-s.dry3)*(RHOI/RHOL));
        if(s.icew[a]<1.e-12){
            double sum=s.unfrozen+s.frozen[a];
            s.water=sum>0.?s.water*s.unfrozen/sum:0.;s.unfrozen=sum;
            s.icew[a]=0.;s.frozen[a]=0.;
        }
    }
    if(s.water>0. && s.unfrozen>1.e-14 && e.temp<240.){
        double aw=s.water/(s.water+k*s.dry3);
        double da=aw-e.awice;
        if(da>.26){
            // Koop et al. (2000): J in cm^-3 s^-1 over 0.26 <= delta aw <= 0.34.
            // Beyond its fitted interval, hold the high-end rate fixed.
            da=fmin(da,.34);
            double lg=-906.7+da*(8502.+da*(-26924.+29180.*da));
            double hazard=pow(10.,lg)*C*1.e6*s.water*dt;
            double newly=s.unfrozen*(-expm1(-hazard));
            if(newly>0.){
                const int a=(t<.03?0:(t<.12?1:(t<.5?2:3)));
                const double total=s.frozen[a]+newly;
                s.icew[a]=(s.icew[a]*s.frozen[a]+s.water*newly)/total;
                s.frozen[a]=total;s.unfrozen-=newly;
            }
        }
    }
}
FN void mass(const Seed &s,double& liquid,double& ice){
    liquid=C*RHOL*s.number*s.water*s.unfrozen;ice=0.;
    for(int a=0;a<NAGES;a++) ice+=C*RHOL*s.number*s.icew[a]*s.frozen[a];
}
FN Seed seed(const double *p,const Source& src,double quant,int bins){
    Seed s={};s.dry=.0005*p[8]*exp(log(p[9])*quant);s.dry3=cube(s.dry);
    s.number=src.volume*p[2]*1e6/bins;s.unfrozen=1.; return s;
}
FN void write_seed(const Seed& s,int j,int bins,double *counts,double *diameters) {
    for(int a=0;a<NAGES;a++){
        int ix=j*STRIDE+a; counts[ix]=s.number*s.frozen[a];
        diameters[ix]=s.frozen[a]>0.?2*cbrt(s.dry3+s.icew[a]*RHOL/RHOI):0.;
    }
    counts[j*STRIDE+NAGES]=s.number*s.unfrozen;
    diameters[j*STRIDE+NAGES]=2*cbrt(s.dry3+s.water);
}
FN void diagnostics(const Source &s,const Environment& e,double liquid,double ice,double minv,double maxsw,
        double mint,double maxliquid,double first,double last,double *o){
    o[0]=e.dry;o[1]=e.volume;o[2]=s.release/.0440128/(P*e.volume/(8.314462618*e.temp))*1e9;
    o[3]=ice;o[4]=e.vapor;o[5]=liquid;o[6]=s.release;o[7]=e.temp;o[8]=e.energy;
    o[9]=e.water;o[10]=minv;o[11]=maxsw;o[12]=mint;o[13]=maxliquid;o[14]=first;o[15]=last;
    o[16]=s.dry;o[17]=s.volume;
}
#ifdef __CUDACC__
__global__ void parcels(const double *p,const double *q,int bins,int steps,double *n,double *d,double *out){
    int i=blockIdx.x,j=threadIdx.x;p+=NINPUT*i;
    __shared__ double L[MAXBIN],I[MAXBIN];
    __shared__ Environment env;
    __shared__ Source src;
    if(j==0)src=source(p);
    __syncthreads();
    Seed s=seed(p,src,q[j],bins);
    const double scale=.002,logclock=log1p(src.age/scale)/steps;
    double minv=1e99,maxsw=0.,mint=1e99,ml=0.,first=-1.,last=-1.;
    for(int t=0;t<=steps;t++){
        const double now=scale*expm1(logclock*t);
        mass(s,L[j],I[j]);__syncthreads();
        for(int st=bins/2;st>0;st/=2){
            if(j<st){L[j]+=L[j+st];I[j]+=I[j+st];}
            __syncthreads();
        }
        if(j==0){
            env=environment(src,now,L[0],I[0]);minv=fmin(env.vapor,minv);maxsw=fmax(maxsw,env.sw);
            mint=fmin(mint,env.temp);ml=fmax(ml,L[0]);if(I[0]>1.e-9 && first<0.)first=now;
            if(I[0]>1.e-9)last=now;
            if(t==steps)diagnostics(src,env,L[0],I[0],minv,maxsw,mint,ml,first,last,out+i*NOUT);
        }
        __syncthreads();
        if(t<steps)grow(s,env,p[10],p[11],(scale+now)*expm1(logclock),now);
        __syncthreads();
    }
    write_seed(s,j,bins,n+i*bins*STRIDE,d+i*bins*STRIDE);
}
#define CK(x) if((x)!=cudaSuccess)return 1
extern "C" int run(const double* p,const double* q,int cases,int bins,int steps,double* n,double* d,double* out){
    double *Pp,*Q,*N,*D,*O;size_t bytes=sizeof(double)*cases*bins*STRIDE;
    CK(cudaMalloc(&Pp,sizeof(double)*NINPUT*cases)); CK(cudaMalloc(&Q,sizeof(double)*bins));
    CK(cudaMalloc(&N,bytes));CK(cudaMalloc(&D,bytes));CK(cudaMalloc(&O,sizeof(double)*NOUT*cases));
    CK(cudaMemcpy(Pp,p,sizeof(double)*NINPUT*cases,cudaMemcpyHostToDevice));CK(cudaMemcpy(Q,q,sizeof(double)*bins,cudaMemcpyHostToDevice));
    parcels<<<cases,bins>>>(Pp,Q,bins,steps,N,D,O);CK(cudaGetLastError());CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(n,N,bytes,cudaMemcpyDeviceToHost));CK(cudaMemcpy(d,D,bytes,cudaMemcpyDeviceToHost));CK(cudaMemcpy(out,O,sizeof(double)*NOUT*cases,cudaMemcpyDeviceToHost));
    cudaFree(Pp);cudaFree(Q);cudaFree(N);cudaFree(D);cudaFree(O);return 0;
}
#else
extern "C" int run(const double *parameters,const double *q,int cases,int bins,int steps,double *counts,double *diam,double *out){
    #pragma omp parallel for schedule(dynamic)
    for(int i=0;i<cases;i++){
        const double *p=parameters+NINPUT*i; Source src=source(p); Seed seeds[MAXBIN];
        for(int j=0;j<bins;j++)seeds[j]=seed(p,src,q[j],bins);
        const double scale=.002,logclock=log1p(src.age/scale)/steps;
        double minv=1e99,maxsw=0.,mint=1e99,ml=0.,first=-1.,last=-1.;
        for(int t=0;t<=steps;t++){
            double now=scale*expm1(logclock*t),l=0.,ice=0.;
            for(int j=0;j<bins;j++){double a,b;mass(seeds[j],a,b);l+=a;ice+=b;}
            Environment e=environment(src,now,l,ice);minv=fmin(e.vapor,minv);maxsw=fmax(maxsw,e.sw);mint=fmin(e.temp,mint);
            ml=fmax(ml,l);if(ice>1.e-9 && first<0.)first=now;if(ice>1.e-9)last=now;
            if(t==steps)diagnostics(src,e,l,ice,minv,maxsw,mint,ml,first,last,out+i*NOUT);
            else for(int j=0;j<bins;j++)grow(seeds[j],e,p[10],p[11],(scale+now)*expm1(logclock),now);
        }
        for(int j=0;j<bins;j++)write_seed(seeds[j],j,bins,counts+i*bins*STRIDE,diam+i*bins*STRIDE);
    }
    return 0;
}
#endif
