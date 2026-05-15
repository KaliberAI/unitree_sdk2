// G1 arm motion recorder.
//
// Subscribes to rt/lowstate at 50 Hz and captures the 17 arm+waist joint
// positions. Leg joints are not touched — sport_mode keeps running normally.
// Saves frames to a binary file that g1_arm_replay can play back.
//
// Usage:
//   g1_arm_record <network_interface> <output_file>
//
// Example:
//   ./g1_arm_record eth0 wave.bin

#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <unitree/idl/hg/LowState_.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>

static const std::string kTopicState = "rt/lowstate";

// Joint index enum matching the G1 motor ordering in LowState.
enum JointIndex {
    kLeftHipPitch = 0,
    kLeftHipRoll,
    kLeftHipYaw,
    kLeftKnee,
    kLeftAnkle,
    kLeftAnkleRoll,

    kRightHipPitch,
    kRightHipRoll,
    kRightHipYaw,
    kRightKnee,
    kRightAnkle,
    kRightAnkleRoll,

    kWaistYaw,
    kWaistRoll,
    kWaistPitch,

    kLeftShoulderPitch,
    kLeftShoulderRoll,
    kLeftShoulderYaw,
    kLeftElbow,
    kLeftWristRoll,
    kLeftWristPitch,
    kLeftWristYaw,

    kRightShoulderPitch,
    kRightShoulderRoll,
    kRightShoulderYaw,
    kRightElbow,
    kRightWristRoll,
    kRightWristPitch,
    kRightWristYaw,
};

// The 17 joints recorded (7 left arm + 7 right arm + 3 waist).
// Leg joints are excluded — they are not part of the arm_sdk interface.
static const std::array<JointIndex, 17> kArmJoints = {
    JointIndex::kLeftShoulderPitch,  JointIndex::kLeftShoulderRoll,
    JointIndex::kLeftShoulderYaw,    JointIndex::kLeftElbow,
    JointIndex::kLeftWristRoll,      JointIndex::kLeftWristPitch,
    JointIndex::kLeftWristYaw,
    JointIndex::kRightShoulderPitch, JointIndex::kRightShoulderRoll,
    JointIndex::kRightShoulderYaw,   JointIndex::kRightElbow,
    JointIndex::kRightWristRoll,     JointIndex::kRightWristPitch,
    JointIndex::kRightWristYaw,
    JointIndex::kWaistYaw,
    JointIndex::kWaistRoll,
    JointIndex::kWaistPitch
};

constexpr int   kNumJoints = 17;
constexpr float kSampleDt  = 0.02f;  // 50 Hz

// ─── Binary file format ────────────────────────────────────────────────────
// Offset  Size   Field
//  0       4     magic      = 0x47314152 ("G1AR")
//  4       4     num_joints (uint32)
//  8       4     dt         (float, seconds per frame)
// 12       4     num_frames (uint32)
// 16      4 * num_joints * num_frames   frame data, row-major (float32)
// ──────────────────────────────────────────────────────────────────────────

constexpr uint32_t kFileMagic = 0x47314152u;

struct FileHeader {
    uint32_t magic;
    uint32_t num_joints;
    float    dt;
    uint32_t num_frames;
};

bool SaveRecording(const std::string& path,
                   const std::vector<std::array<float, kNumJoints>>& frames,
                   float dt) {
    std::ofstream f(path, std::ios::binary);
    if (!f) {
        std::cerr << "Cannot open file for writing: " << path << "\n";
        return false;
    }
    FileHeader hdr{kFileMagic, kNumJoints, dt,
                   static_cast<uint32_t>(frames.size())};
    f.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    for (const auto& frame : frames) {
        f.write(reinterpret_cast<const char*>(frame.data()),
                kNumJoints * sizeof(float));
    }
    return f.good();
}

int main(int argc, char const* argv[]) {
    if (argc < 3) {
        std::cout << "Usage: " << argv[0]
                  << " <network_interface> <output_file>\n"
                  << "Example: " << argv[0] << " eth0 wave.bin\n";
        return -1;
    }

    const std::string network_interface = argv[1];
    const std::string filepath          = argv[2];

    unitree::robot::ChannelFactory::Instance()->Init(0, network_interface);

    using LowState = unitree_hg::msg::dds_::LowState_;
    LowState state_msg{};
    std::mutex state_mutex;

    unitree::robot::ChannelSubscriberPtr<LowState> sub;
    sub.reset(new unitree::robot::ChannelSubscriber<LowState>(kTopicState));
    sub->InitChannel(
        [&](const void* msg) {
            auto s = reinterpret_cast<const LowState*>(msg);
            std::lock_guard<std::mutex> lk(state_mutex);
            memcpy(&state_msg, s, sizeof(LowState));
        }, 1);

    std::cout << "Waiting for lowstate..." << std::flush;
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    std::cout << " OK\n";

    std::cout << "Press ENTER to start recording...\n";
    std::cin.get();

    std::vector<std::array<float, kNumJoints>> frames;
    std::atomic<bool> stop_flag{false};

    // Capture thread: samples joint positions at kSampleDt intervals
    std::thread record_thread([&]() {
        auto period = std::chrono::milliseconds(
            static_cast<int>(kSampleDt * 1000.f));
        while (!stop_flag.load()) {
            std::array<float, kNumJoints> frame{};
            {
                std::lock_guard<std::mutex> lk(state_mutex);
                for (int i = 0; i < kNumJoints; ++i) {
                    frame[i] = state_msg.motor_state().at(kArmJoints[i]).q();
                }
            }
            frames.push_back(frame);
            std::this_thread::sleep_for(period);
        }
    });

    std::cout << "Recording... Press ENTER to stop.\n";
    std::cin.get();
    stop_flag.store(true);
    record_thread.join();

    float total_sec = static_cast<float>(frames.size()) * kSampleDt;
    std::cout << "Captured " << frames.size() << " frames ("
              << total_sec << " s).\n";
    std::cout << "Saving to: " << filepath << " ... " << std::flush;

    if (SaveRecording(filepath, frames, kSampleDt)) {
        std::cout << "done.\n";
    } else {
        std::cerr << "FAILED.\n";
        return -1;
    }

    return 0;
}
