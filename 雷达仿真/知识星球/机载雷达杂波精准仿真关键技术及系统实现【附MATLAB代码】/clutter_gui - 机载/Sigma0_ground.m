function sigma0_ground = Sigma0_ground (thetag,A,B,C,D,lambda, clasify, frequence0)
%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%*******反射系数产生程序                                ****************%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% thetag 入射余角
% lambda 波长
global automatic_ground_flag;
if (automatic_ground_flag==1)
     miu  = sqrt(frequence0/1e9)/4.7;
     sigma0_ground= A * D * sin(thetag) / lambda + miu * ((cot(C))^2) * exp(-(tan(B - thetag) / tan(C))^2);
else
switch clasify(3)
    case 1
        A = 0.00126;
        B = pi/2;
        beta0 = 0.14;
        sigmac = 1;
        miu  = sqrt(frequence0/1e9)/4.7;
        thetac = asin(lambda/(4*pi*(9.3*beta0^2.2)));
        if thetag < thetac
            K = 1;
            sigmac = (thetag / thetac).^K;
        end
        sigma0_ground= A * sigmac * sin(thetag) / lambda + miu * ((cot(beta0))^2) * exp(-(tan(B - thetag) / tan(beta0))^2);
    case 2
        A = 0.0126;
        B = pi/2;
        beta0 = 0.4;
        sigmac = 1;
        miu  = sqrt(frequence0/1e9)/4.7;
        sigma0_ground = A * sigmac * sin(thetag) / lambda + miu * ((cot(beta0))^2) * exp(-(tan(B - thetag) / tan(beta0))^2);
    case 3
        A = 0.04;
        B = 1.24;
        beta0 = 0.5;
        sigmac = 1;
        miu  = sqrt(frequence0/1e9)/4.7;
        sigma0_ground = A * sigmac * sin(thetag) / lambda + miu * ((cot(beta0))^2) * exp(-(tan(B - thetag) / tan(beta0))^2);
    otherwise 
        A = 0.004;
        B = pi/2;
        beta0 = 0.2;
        sigmac = 1;
        miu  = sqrt(frequence0/1e9)/4.7;
        sigma0_ground = A * sigmac * sin(thetag) / lambda + miu * ((cot(beta0))^2) * exp(-(tan(B - thetag) / tan(beta0))^2);
end
end