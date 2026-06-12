#ifndef WORKLOAD_RUNNER_H
#define WORKLOAD_RUNNER_H

#include "types.h"
#include <vector>

namespace accel_sim {

class WorkloadRunner {
public:
    explicit WorkloadRunner(const ArchConfig& config);
    
    // Generate schedule for the configured workload(s)
    std::vector<LayerSchedule> generate_schedule();
    
private:
    ArchConfig config_;
    
    int bytes_per_element() const;
    int bytes_per_element(const std::string& precision) const;
    
    LayerSchedule schedule_for_workload(const WorkloadConfig& wl);
    LayerSchedule schedule_conv2d(const WorkloadConfig& wl);
    LayerSchedule schedule_matmul(const WorkloadConfig& wl);
    LayerSchedule schedule_depthwise_conv(const WorkloadConfig& wl);
    LayerSchedule schedule_fc(const WorkloadConfig& wl);
    LayerSchedule schedule_max_pool2d(const WorkloadConfig& wl);
    LayerSchedule schedule_avg_pool2d(const WorkloadConfig& wl);
    LayerSchedule schedule_relu(const WorkloadConfig& wl);
};

} // namespace accel_sim

#endif // WORKLOAD_RUNNER_H
