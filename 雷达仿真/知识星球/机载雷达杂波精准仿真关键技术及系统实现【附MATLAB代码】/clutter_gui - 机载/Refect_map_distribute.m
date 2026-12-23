function reflect_patch =Refect_map_distribute(prf, lambda, re_num, azi_num, dis_num, azi_step,r_step,hight,c_velocity,sita,gama,beta,distribute_array,theta0,phi0,theta_0,phi_0,platform_v)
%%基准图杂波反射系数参数
global map_h_data;
global map_data;
global simulation_method_flag;
global beamform_flag;
global borm_step_azi;
global borm_step_ele;
global beam_form_g;
global map_h_flag;
total_num = re_num*azi_num*dis_num;
if(simulation_method_flag)
    if(length(map_data)<=total_num)
              num_g=fix(total_num/length(map_data));
              num_t=total_num-num_g*length(map_data);
              sst_g=map_data;
              for i=1:num_g-1;
                  sst_g=cat(2,sst_g,map_data);
              end
              array_t=map_data(1:num_t);
              map_data=cat(2,sst_g,array_t);
    else
     map_data=map_data((fix(length(map_data)/2)-fix(total_num/2))+1:(fix(length(map_data)/2)+fix(total_num/2)));
    end
    distribute_array=reshape(map_data,re_num,dis_num , azi_num);
else
   distribute_array = reshape(distribute_array,re_num,dis_num , azi_num);
end
if(beamform_flag)
j = sqrt(-1);
r_distance=hight./sin(phi0);
if((r_distance-ceil(dis_num/2)* r_step)>hight)
      r_dis = r_distance + (ceil(-dis_num/2) : ceil(dis_num/2)-1) .*  r_step;
      dis_phi_g = asin(hight ./ r_dis);%%%每个距离单元的俯仰角
      dis_phi_g(fix(dis_num/2) + 1) = azi_step/100000;%防止溢出antena_gain 中产生NaN
 else
      r_dis=r_distance + (0 : dis_num-1) .*  r_step;
      dis_phi_g = asin(hight ./ r_dis);%%%每个距离单元的俯仰角
      dis_phi_g(1) =dis_phi_g(1)-azi_step;%防止溢出antena_gain 中产生NaN
end
dis_theta = theta0+(ceil(-(azi_num/2)) : ceil(azi_num/2)-1) .* azi_step;%%%每个距离单元的方位角
dis_theta(fix(azi_num/2) + 1) = dis_theta(fix(azi_num/2) + 1)+azi_step/100000;%防止溢出antena_gain 中产生NaN
temp = lambda / sqrt(((4*pi)^3));
reflect_patch = zeros(re_num,dis_num , azi_num);
R_x=[cos(sita),sin(sita),0; -sin(sita),cos(sita),0; 0,0,1];
R_y=[cos(gama),0,-sin(gama);0,1,0;sin(gama),0,cos(gama)];
for k = 1 : re_num
    for m = 1 : azi_num
        for n = 1 : dis_num
            if(map_h_flag)
             dis_phi(n)=asin(sin(dis_phi_g(n))-map_h_data(n,m)./r_dis(n));
            else
             dis_phi(n)=dis_phi_g(n);
            end
            dopple = 2*c_velocity./lambda+2*platform_v *( cos(gama)*cos(sita)*cos(dis_theta(m)) * cos(dis_phi(n))+ cos(gama)*sin(sita)*cos(dis_phi(n))*sin(dis_theta(m))-sin(dis_phi(n))*sin(gama))./ lambda;
            R_z=[cos(dis_theta(m))*cos(dis_phi(n));cos(dis_phi(n))*sin(dis_theta(m));sin(dis_phi(n))];
            R_com=R_x*R_y*R_z;
            theta_phi(2) =asin(R_com(3));
            theta_phi(1) = acos(R_com(1)/cos(theta_phi(2)));
            theta_num = fix((theta_phi(1))./borm_step_azi);
            phi_num = fix((theta_phi(2)+pi/2)./borm_step_ele);
            antena_gain = beam_form_g(phi_num,theta_num);
            
            reflect_patch(k,n,m) = temp *  antena_gain  * double(distribute_array(k,n,m))*exp(j*2*pi*dopple*(k-1)/prf) ./ (r_dis(n).^2);
        end
    end
    waitbar(k/re_num);
end
else
j = sqrt(-1);
r_distance=hight./sin(phi0);
if((r_distance-ceil(dis_num/2)* r_step)>hight)
      r_dis = r_distance + (ceil(-dis_num/2) : ceil(dis_num/2)-1) .*  r_step;
      dis_phi_g = asin(hight ./ r_dis);%%%每个距离单元的俯仰角
      dis_phi_g(fix(dis_num/2) + 1) = azi_step/100000;%防止溢出antena_gain 中产生NaN
 else
      r_dis=r_distance + (0 : dis_num-1) .*  r_step;
      dis_phi_g = asin(hight ./ r_dis);%%%每个距离单元的俯仰角
      dis_phi_g(1) =dis_phi_g(1)-azi_step;%防止溢出antena_gain 中产生NaN
end
dis_theta = theta0+(ceil(-(azi_num/2)) : ceil(azi_num/2)-1) .* azi_step;%%%每个距离单元的方位角
if(sita*180/pi<azi_num)
dis_theta(fix(azi_num/2) + 1 +sita*180/pi) = dis_theta(fix(azi_num/2) + 1)+azi_step/100000;%防止溢出antena_gain 中产生NaN
else
dis_theta(fix(azi_num/2) + 1 ) = dis_theta(fix(azi_num/2) + 1)+azi_step/100000;%防止溢出antena_gain 中产生NaN    
end
distribute_array = reshape(distribute_array,re_num,dis_num , azi_num);
temp = lambda / sqrt(((4*pi)^3));
reflect_patch = zeros(re_num,dis_num , azi_num);
R_x=[cos(sita),sin(sita),0; -sin(sita),cos(sita),0; 0,0,1];
R_y=[cos(gama),0,-sin(gama);0,1,0;sin(gama),0,cos(gama)];
for k = 1 : re_num
    for m = 1 : azi_num
        for n = 1 : dis_num
            if(map_h_flag)
             dis_phi(n)=asin(sin(dis_phi_g(n))-map_h_data(n,m)./r_dis(n));
            else
             dis_phi(n)=dis_phi_g(n);
            end
            dopple = 2*c_velocity./lambda+2*platform_v *( cos(gama)*cos(sita)*cos(dis_theta(m)) * cos(dis_phi(n))+ cos(gama)*sin(sita)*cos(dis_phi(n))*sin(dis_theta(m))-sin(dis_phi(n))*sin(gama))./ lambda;
            R_z=[cos(dis_theta(m))*cos(dis_phi(n));cos(dis_phi(n))*sin(dis_theta(m));sin(dis_phi(n))];
            R_com=R_x*R_y*R_z;
            theta_phi(2) =asin(R_com(3));
            theta_phi(1) = acos(R_com(1)/cos(theta_phi(2)));
            antena_gain = Antena_gain(theta0,phi0,theta_0,phi_0, theta_phi); %天线增益
            reflect_patch(k,n,m) = temp *  antena_gain  * double(distribute_array(k,n,m))*exp(j*2*pi*dopple*(k-1)/prf) ./ (r_dis(n).^2);
        end 
    end
    waitbar(k/re_num);
end
end
