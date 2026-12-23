%%%%------非线性变换程序-------
%%%%  相关相干K分布杂波产生过程中的非线性变换表
%%%%=======================================================================
function s = nonlinear_eq_sirp(z,nu)
%%%  本程序用来计算一个非线性方程：gammainc(nu*s*s,nu)=1-erf(z)给定z计算s
for m=1:length(z);
    max_s=10;
    min_s=0;
    isexistmax=0;
    F_z=0.5+0.5*erf(z(m)/sqrt(2));
    if (F_z>0.9999999)%可“help gammainc”,F_z=1时，s->inf
        s(m)=inf;
    else
        for k=1:10000;
            if (gammainc(2*nu*max_s*max_s/pi,nu)<F_z)%若F_z超过在s区间gammainc的取值，
                min_s=max_s;                         %则改变（扩大）s的取值.
                max_s=max_s*2;
            else
                isexistmax=1;break;
            end
        end
    end
    if (isexistmax==1)
        s(m)=0.5*(max_s+min_s);%二分法
        s0=0;
        for k=1:10000;
            if (gammainc(2*nu*s(m)*s(m)/pi,nu)>F_z)
                max_s=s(m);
            else
                min_s=s(m);
            end
            s0=s(m);
            s(m)=0.5*(max_s+min_s);
            if (abs(s(m)-s0)<0.0001)%精度
                break;
            end
        end  
    end
end