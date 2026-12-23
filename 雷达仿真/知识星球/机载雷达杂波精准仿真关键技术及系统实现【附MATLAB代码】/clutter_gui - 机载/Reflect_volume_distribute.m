function reflect_patch = Reflect_volume_distribute(prf, lambda, re_num, azi_num,ele_num, dis_num, azi_step,ele_step,r_step,hight,c_velocity,sita,gama,beta,distribute_array,clasify,theta0,phi0,theta_0,phi_0,platform_v,rain_ratio)
%%

global beamform_flag;
global borm_step_azi;
global borm_step_ele;
global beam_form_g;
if(beamform_flag)
j = sqrt(-1);
r_distance=hight./sin(phi0);
r_dis = r_distance + (ceil(-dis_num/2) : ceil(dis_num/2)-1) .*  r_step;
azi_theta =theta0+(ceil(-(azi_num/2)) : ceil(azi_num/2)-1) .* azi_step;
azi_theta(fix(azi_num/2) + 1) = azi_theta(fix(azi_num/2) + 1)+azi_step/100000;%防止溢出antena_gain 中产生NaN
ele_theta =phi0+(ceil(-(ele_num/2)) : ceil(ele_num/2)-1) .* ele_step;
ele_theta(fix(ele_num/2) + 1) = ele_theta(fix(ele_num/2) + 1)+ele_step/100000;%防止溢出antena_gain 中产生NaN
distribute_array = reshape(distribute_array,re_num,dis_num , azi_num,ele_num);
temp = lambda / sqrt(((4*pi)^3));
reflect_patch = zeros(re_num,dis_num ,azi_num,ele_num);
R_x=[cos(sita),sin(sita),0; -sin(sita),cos(sita),0; 0,0,1];
R_y=[cos(gama),0,-sin(gama);0,1,0;sin(gama),0,cos(gama)];
for k = 1 : re_num
    for n = 1 : dis_num
        patch_acreage = ele_step * azi_step* ( r_dis(n)^2) * r_step;
        for m = 1 : azi_num
            for r = 1 : ele_num
            sigma_0 = Clo_rain_sigma0(rain_ratio, lambda, clasify);
            dopple = 2*c_velocity./lambda+2*platform_v *( cos(gama)*cos(sita)*cos(azi_theta(m)) * cos(ele_theta(r))+ cos(gama)*sin(sita)*cos(ele_theta(r))*sin(azi_theta(m))-sin(ele_theta(r))*sin(gama))./ lambda;
            R_z=[cos(azi_theta(m))*cos(ele_theta(r));cos(ele_theta(r))*sin(azi_theta(m));sin(ele_theta(r))];
            R_com=R_x*R_y*R_z;
            theta_phi(2) =asin(R_com(3));
            theta_phi(1) = acos(R_com(1)/cos(theta_phi(2)));
            theta_num = fix((theta_phi(1))./borm_step_azi);
            phi_num = fix((theta_phi(2)+pi/2)./borm_step_ele);
            antena_gain = beam_form_g(phi_num,theta_num);
            reflect_patch(k,n,m,r) = temp * sqrt(sigma_0 * patch_acreage * antena_gain) * distribute_array(k,n,m)*exp(j*2*pi*dopple*(k-1)/prf) ./ (r_dis(n).^2);
            end
        end
    end
    waitbar(k/re_num);
end
else
j = sqrt(-1);
r_distance=hight./sin(phi0);
r_dis = r_distance + (ceil(-dis_num/2) : ceil(dis_num/2)-1) .*  r_step;
azi_theta =theta0+(ceil(-(azi_num/2)) : ceil(azi_num/2)-1) .* azi_step;
ele_theta =phi0+(ceil(-(ele_num/2)) : ceil(ele_num/2)-1) .* ele_step;
ele_theta(fix(ele_num/2) + 1) = ele_theta(fix(ele_num/2) + 1)+ele_step/100000;%防止溢出antena_gain 中产生NaN
if(sita*180/pi<azi_num)
azi_theta(fix(azi_num/2) + 1 +sita*180/pi) = azi_theta(fix(azi_num/2) + 1)+azi_step/100000;%防止溢出antena_gain 中产生NaN
else
azi_theta(fix(azi_num/2) + 1 ) = azi_theta(fix(azi_num/2) + 1)+azi_step/100000;%防止溢出antena_gain 中产生NaN    
end
distribute_array = reshape(distribute_array,re_num,dis_num , azi_num,ele_num);
temp = lambda / sqrt(((4*pi)^3));
reflect_patch = zeros(re_num,dis_num ,azi_num,ele_num);
R_x=[cos(sita),sin(sita),0; -sin(sita),cos(sita),0; 0,0,1];
R_y=[cos(gama),0,-sin(gama);0,1,0;sin(gama),0,cos(gama)];
for k = 1 : re_num
    for n = 1 : dis_num
        for m = 1 : azi_num
            for r = 1 : ele_num
                patch_acreage = ele_step * azi_step* ( r_dis(n)^2) * r_step;
                sigma_0 = Clo_rain_sigma0(rain_ratio, lambda, clasify);
                dopple = 2*c_velocity./lambda+2*platform_v *( cos(gama)*cos(sita)*cos(azi_theta(m)) * cos(ele_theta(r))+ cos(gama)*sin(sita)*cos(ele_theta(r))*sin(azi_theta(m))-sin(ele_theta(r))*sin(gama))./ lambda;
                R_z=[cos(azi_theta(m))*cos(ele_theta(r));cos(ele_theta(r))*sin(azi_theta(m));sin(ele_theta(r))];
                R_com=R_x*R_y*R_z;
                theta_phi(2) =asin(R_com(3));
                theta_phi(1) = acos(R_com(1)/cos(theta_phi(2)));
                antena_gain = Antena_gain(theta0,phi0,theta_0,phi_0,theta_phi); %天线增益
                reflect_patch(k,n,m,r) = temp * sqrt(sigma_0 * patch_acreage * antena_gain) * distribute_array(k,n,m)*exp(j*2*pi*dopple*(k-1)/prf) ./ (r_dis(n).^2);
            end
        end
    end
    waitbar(k/re_num);
end
end