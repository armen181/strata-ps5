// CPU-only ownership/AIO integration. Fake device aliases are never dereferenced
// by a GPU. No HIP allocation/registration is performed by these added tests.
#define main q38_transport_main
#include "q38_transport_base.cpp"
#undef main
#include <atomic>
#include <fcntl.h>
#include <unistd.h>

namespace strata::core {
struct DemandAheadTestAccess {
    static void run(const std::string& folder) {
        const std::string path=folder+"/ahead-io-fixture.bin";
        int file=::open(path.c_str(),O_CREAT|O_EXCL|O_RDWR,0600);
        require(file>=0,"create AIO fixture");
        std::vector<uint8_t> bytes(4096);
        for (int key=0;key<8;++key) std::memset(bytes.data()+512*key,key+17,512);
        require(::write(file,bytes.data(),bytes.size())==(ssize_t)bytes.size(),"write AIO fixture");
        ::close(file);
        file=::open(path.c_str(),O_RDONLY|O_DIRECT);
        require(file>=0,"open AIO fixture direct");
        void* arena=nullptr;
        require(posix_memalign(&arena,4096,4096)==0,"aligned CPU arena");
        {
            FileExpertSource s;
            s.n_layers_=2; s.n_expert_=4;
            s.layer_offsets_={0,2048}; s.layer_blob_bytes_={512,512};
            s.direct_.push_back((void*)(intptr_t)file);
            s.complement_host_=(uint8_t*)arena; s.complement_device_=(uint8_t*)arena;
            s.complement_bytes_=2048; s.complement_pinned_=s.complement_registered_=true;
            const uint64_t no=UINT64_MAX;
            require(s.demand_slots_.init({0,512,1024,1536,no,no,no,no},std::vector<uint64_t>(8,512),2048),"mock slots init");
            s.demand_ahead_mark_.assign(8,0); s.demand_ahead_pending_.reserve(8);
            s.demand_active_=true; s.demand_ahead_closed_=false;
            s.demand_cache_window();
            const auto ticket=s.demand_prediction_ticket();
            s.demand_slots_.find(0); // represents a current GPU consumer
            const int32_t predicted[]={1,2};
            s.demand_predict(1,predicted,2,ticket,1);
            require(s.demand_ahead_reads_==1 && s.demand_slots_.contains(5),"bounded actual AIO prediction");
            require(s.demand_slots_.contains(0),"prediction overwrote current consumer");
            const size_t q=s.demand_slots_.find(5);
            for (size_t b=0;b<512;++b) require(((uint8_t*)arena)[s.demand_slots_.slot(q).offset+b]==22,"AIO payload differs");
            const int32_t wanted=1;
            require(s.retain_demands_planned(1,&wanted,1,[&](const auto* alias,const auto* pending){
                require(alias[0]!=0 && !pending[0],"completed prediction classified pending"); return true;
            }),"serve ready prediction");
            require(s.demand_ahead_used_==1 && s.demand_reads_==0,"ready prediction reread");
            s.demand_predict(1,predicted,2,ticket,2);
            require(s.demand_ahead_reads_==1,"late prediction accepted");
            s.demand_cache_window();
            s.demand_predict(1,predicted,2,ticket,2);
            require(s.demand_ahead_reads_==1,"stale ticket accepted");
            // Deterministically park an actual source reservation in flight;
            // use a CPU publisher to check the real demand join and failure path.
            for (int fail=0;fail<2;++fail) {
                s.demand_cache_window();
                const size_t key=fail?7:6;
                const size_t slot=s.demand_slots_.reserve(key,512);
                require(slot!=detail::DemandSlots::none,"mock pending reservation");
                s.demand_ahead_pending_.push_back({key,slot}); s.demand_ahead_mark_[key]=1;
                std::atomic<bool> planned{false};
                std::thread publisher([&] {
                    while (!planned.load(std::memory_order_acquire)) std::this_thread::yield();
                    {
                        std::lock_guard<std::mutex> lock(s.demand_mu_);
                        s.demand_slots_.publish(slot,!fail);
                        s.demand_ahead_failed_=fail;
                        s.demand_ahead_pending_.clear();
                    }
                    s.demand_ahead_cv_.notify_all();
                });
                const int32_t id=(int32_t)(key-4);
                const bool ok=s.retain_demands_planned(1,&id,1,[&](const auto* alias,const auto* pending){
                    require(alias[0] && pending[0],"in-flight alias not gated cold");
                    require(!s.demand_slots_.contains(key),"pending data visible before publication");
                    planned.store(true,std::memory_order_release); return true;
                });
                publisher.join();
                require(ok==!fail,"join/failure outcome incorrect");
                require(s.demand_reads_==0,"joined prediction reread by demand");
            }
            require(s.demand_ahead_joined_==2,"pending joins not recorded");

            // Frequency reset preserves ready ownership and refuses predictions
            // that were computed for the preceding conversation's ticket.
            s.demand_ahead_failed_=false;
            s.demand_cache_window();
            const auto previous_ticket=s.demand_prediction_ticket();
            std::vector<size_t> owners;
            for (size_t q=0;q<s.demand_slots_.size();++q)
                owners.push_back(s.demand_slots_.slot(q).owner);
            setenv("STRATA_PS5_REQUEST_FREQ_RESET","1",1);
            setenv("STRATA_PS5_DEMAND_POLICY","cycle-frequency",1);
            s.demand_cache_request();
            require(s.demand_prediction_ticket()==previous_ticket+1,"request reset retained stale ticket");
            for (size_t q=0;q<owners.size();++q)
                require(owners[q]==s.demand_slots_.slot(q).owner,"request reset lost a valid owner");
            const auto before_reset_prediction=s.demand_ahead_reads_;
            s.demand_predict(1,predicted,2,previous_ticket,2);
            require(s.demand_ahead_reads_==before_reset_prediction,"request reset accepted stale prediction");
            unsetenv("STRATA_PS5_REQUEST_FREQ_RESET");
            unsetenv("STRATA_PS5_DEMAND_POLICY");
            s.demand_ahead_closed_=true;
            const auto reads=s.demand_ahead_reads_;
            s.demand_predict(1,predicted,2,s.demand_prediction_ticket(),1);
            require(s.demand_ahead_reads_==reads,"closed cache accepted prediction");
            // Prevent the mock alias metadata from invoking any HIP cleanup.
            s.complement_pinned_=s.complement_registered_=false;
            s.complement_host_=s.complement_device_=nullptr;
            s.direct_.clear();
        }
        std::free(arena); ::close(file); ::unlink(path.c_str());
        std::puts("bounded ahead: real CPU direct AIO, budget, current-owner protection, stale/late refusal, ready hit, pending join, failure and close checks passed");
    }
};
}

int main(int argc,char** argv) {
    const int rc=q38_transport_main(argc,argv);
    if (rc) return rc;
    try { strata::core::DemandAheadTestAccess::run(argv[1]); }
    catch (const std::exception& e) { std::fprintf(stderr,"ahead test: %s\n",e.what()); return 1; }
    return 0;
}
